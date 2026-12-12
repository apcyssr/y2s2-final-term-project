from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import service
from .. import auth

router = APIRouter(prefix="/api/rag", tags=["rag"])
MAX_BYTES = 5 * 1024 * 1024


class Ask(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(4, ge=1, le=8)


@router.post("/upload")
def upload(file: UploadFile = File(...), _: dict = Depends(auth.current_user)):
    name = file.filename or "document"
    if not name.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(415, "PDF/TXT/MD만 가능합니다 / PDF, TXT, MD only")
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "5MB 이하만 가능합니다 / max 5MB")
    try:
        chunks = service.add_document(name, service.read_text(name, data))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(502, f"embedding 실패 / embedding failed: {str(e)[:200]}")
    return {"filename": name, "chunks": chunks}


@router.get("/documents")
def documents(_: dict = Depends(auth.current_user)):
    return {"documents": service.list_documents()}


@router.delete("/documents")
def reset(_: dict = Depends(auth.require_admin)):     # 관리자만 / เฉพาะแอดมิน
    service.reset()
    return {"ok": True}


@router.post("/ask")
def ask(body: Ask, _: dict = Depends(auth.current_user)):
    try:
        return service.ask(body.question, body.k)
    except Exception as e:
        raise HTTPException(502, f"답변 생성 실패 / failed: {str(e)[:200]}")
