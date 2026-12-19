from __future__ import annotations
import hashlib, json, os, re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from control_plane.configuration import load_config

try:
    import fcntl
except ImportError:  # Windows development and unit-test hosts
    fcntl = None
    import msvcrt

TOKEN_RE=re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|[\u4e00-\u9fff]{2,}")
FORBIDDEN=[
    (re.compile(r"(?:^|\s)/(?:root|home|workspace|tmp)/"),"filesystem paths are not reusable memory"),
    (re.compile(r"(?:project_json_src|host_tiling_src|host_operator_src|kernel_src|python_bind_src|model_src)"),"six-part source bundles are not allowed"),
    (re.compile(r"```[\s\S]{500,}```"),"large code blocks are not allowed"),
    (re.compile(r"(?:hidden test|expected output|golden output)",re.I),"test answers are not allowed"),
]

def now(): return datetime.now(timezone.utc).isoformat()
def tokens(text): return {x.lower() for x in TOKEN_RE.findall(text or "")}

@contextmanager
def exclusive_lock(stream):
    if fcntl is not None:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(stream,fcntl.LOCK_UN)
        return
    stream.seek(0)
    msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
    try: yield
    finally:
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

class MemoryStore:
    def __init__(self, root: Path, run_id: str, op: str, category: str, config: dict | None = None):
        settings=(config or load_config())["memory"]
        self.top_k=int(settings["top_k"]); self.max_item_chars=int(settings["max_item_chars"])
        self.max_read_chars=int(settings["injection_max_chars"]); self.max_writes_per_run=int(settings["writes_per_run"])
        self.root=root.resolve(); self.run_id=run_id; self.op=op; self.category=category
        self.canonical=self.root/"canonical.jsonl"; self.candidate=self.root/"candidates"/f"{run_id}.jsonl"; self.audit=self.root/"audit.jsonl"
        (self.root/"candidates").mkdir(parents=True,exist_ok=True)

    def _append(self,path:Path,row:dict):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("a",encoding="utf-8") as f:
            with exclusive_lock(f):
                f.seek(0,os.SEEK_END); f.write(json.dumps(row,ensure_ascii=False)+"\n"); f.flush(); os.fsync(f.fileno())

    def _load(self,path:Path):
        if not path.exists(): return []
        out=[]
        for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
        return out

    def read(self,query:str,allowed_ids=None):
        query=(query or "")[:4000]; q=tokens(f"{query} {self.op} {self.category}")
        scored=[]
        for index,row in enumerate(self._load(self.canonical)):
            if allowed_ids is not None and row.get("memory_id") not in allowed_ids: continue
            r=tokens(f"{row.get('content','')} {' '.join(row.get('tags',[]))} {row.get('op','')} {row.get('category','')}")
            overlap=len(q&r); union=max(1,len(q|r)); score=overlap/union
            if row.get("category")==self.category: score+=0.20
            if row.get("op")==self.op: score+=0.10
            score+=min(index,10000)*1e-8
            scored.append((score,index,row))
        chosen=[]; size=0
        for score,_,row in sorted(scored,reverse=True)[:self.top_k]:
            content=row.get("content","")
            if size+len(content)>self.max_read_chars: content=content[:max(0,self.max_read_chars-size)]
            if not content: break
            chosen.append({"memory_id":row.get("memory_id"),"content":content,"tags":row.get("tags",[]),"source_operator":row.get("op"),"score":round(score,6)})
            size+=len(content)
        self._append(self.audit,{"time":now(),"event":"read","run_id":self.run_id,"op":self.op,"query":query[:500],"returned_ids":[x["memory_id"] for x in chosen]})
        return {"memories":chosen,"count":len(chosen),"top_k":self.top_k,"initially_empty":not self.canonical.exists()}

    def write(self,content:str,tags:list[str]|None=None):
        content=(content or "").strip(); tags=[str(x).strip().lower()[:64] for x in (tags or []) if str(x).strip()][:8]
        if not content: return {"accepted":False,"reason":"content is empty"}
        if len(content)>self.max_item_chars: return {"accepted":False,"reason":f"content exceeds {self.max_item_chars} characters"}
        for pattern,reason in FORBIDDEN:
            if pattern.search(content): return {"accepted":False,"reason":reason}
        existing=self._load(self.candidate)
        if len(existing)>=self.max_writes_per_run: return {"accepted":False,"reason":f"at most {self.max_writes_per_run} candidate memories are allowed per operator session"}
        row={"schema_version":1,"candidate_id":hashlib.sha256(f"{self.run_id}\n{content}".encode()).hexdigest()[:20],"run_id":self.run_id,"op":self.op,"category":self.category,"content":content,"tags":tags,"created_at":now()}
        self._append(self.candidate,row); self._append(self.audit,{"time":now(),"event":"candidate_write","run_id":self.run_id,"op":self.op,"candidate_id":row["candidate_id"]})
        return {"accepted":True,"candidate_id":row["candidate_id"],"message":"candidate saved; it will be committed only if final compilation succeeds"}

    def finalize(self,commit:bool,reason:str):
        candidates=self._load(self.candidate); committed=[]
        if commit:
            with self.canonical.open("a+",encoding="utf-8") as stream:
                with exclusive_lock(stream):
                    existing_ids={x.get("memory_id") for x in self._load(self.canonical)}
                    stream.seek(0,os.SEEK_END)
                    for row in candidates:
                        mid=hashlib.sha256(f"{row['op']}\n{row['content']}".encode()).hexdigest()[:20]
                        if mid in existing_ids: continue
                        final={"schema_version":1,"memory_id":mid,"op":row["op"],"category":row["category"],"content":row["content"],"tags":row["tags"],"source_run_id":self.run_id,"verified_compile_success":True,"committed_at":now()}
                        stream.write(json.dumps(final,ensure_ascii=False)+"\n")
                        committed.append(mid); existing_ids.add(mid)
                    stream.flush(); os.fsync(stream.fileno())
        if self.candidate.exists(): self.candidate.unlink()
        self._append(self.audit,{"time":now(),"event":"finalize","run_id":self.run_id,"op":self.op,"commit":commit,"reason":reason,"candidate_count":len(candidates),"committed_ids":committed})
        return {"candidate_count":len(candidates),"committed_ids":committed,"discarded":len(candidates)-len(committed) if not commit else 0}
