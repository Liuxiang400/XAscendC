from __future__ import annotations
import ast, io, tokenize
from pathlib import Path

REQUIRED=("project_json_src","host_tiling_src","host_operator_src","kernel_src","python_bind_src","model_src")

def validate_submission(path: Path) -> dict:
    if not path.is_file(): return {"valid":False,"stage":"submission_format","message":"submission/operator.txt is missing"}
    text=path.read_text(encoding="utf-8",errors="strict")
    try: tree=ast.parse(text,filename=str(path))
    except SyntaxError as exc: return {"valid":False,"stage":"submission_format","message":f"Python syntax error at line {exc.lineno}: {exc.msg}"}
    comments=[]
    try:
        comments=[tok.start[0] for tok in tokenize.generate_tokens(io.StringIO(text).readline) if tok.type==tokenize.COMMENT]
    except tokenize.TokenError as exc:
        return {"valid":False,"stage":"submission_format","message":f"tokenization error: {exc}"}
    if comments: return {"valid":False,"stage":"submission_format","message":f"top-level artifact must not contain comments (first comment line {comments[0]})"}
    values={}
    for index,node in enumerate(tree.body,1):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
            return {"valid":False,"stage":"submission_format","message":f"top-level statement {index} is not a simple assignment"}
        name=node.targets[0].id
        if name not in REQUIRED: return {"valid":False,"stage":"submission_format","message":f"unexpected top-level assignment: {name}"}
        if name in values: return {"valid":False,"stage":"submission_format","message":f"duplicate assignment: {name}"}
        try: value=ast.literal_eval(node.value)
        except Exception: return {"valid":False,"stage":"submission_format","message":f"{name} must be a string literal"}
        if not isinstance(value,str) or not value.strip(): return {"valid":False,"stage":"submission_format","message":f"{name} must be a non-empty string"}
        values[name]=value
    missing=[x for x in REQUIRED if x not in values]
    if missing: return {"valid":False,"stage":"submission_format","message":f"missing assignments: {', '.join(missing)}"}
    if len(tree.body)!=len(REQUIRED): return {"valid":False,"stage":"submission_format","message":"artifact must contain exactly six assignments"}
    return {"valid":True,"stage":"submission_format","message":"valid six-assignment artifact"}

