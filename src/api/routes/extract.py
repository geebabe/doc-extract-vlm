from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Type

from src.schemas.request import ExtractURLRequest
from src.schemas.invoice import InvoiceExtraction, InvoiceResponse
from src.schemas.id_card import IDCardExtraction, IDCardResponse
from src.schemas.general import GeneralDocumentExtraction, GeneralDocumentResponse
from src.services.vlm_processor import VLLMDocumentProcessor
from src.api.dependencies import get_vlm_processor
from src.core.logger import logger

router = APIRouter()


async def _process_file(file: UploadFile, processor: VLLMDocumentProcessor, schema_class: Type[BaseModel], route_key: str = "general"):
    try:
        data = await file.read()
        logger.info(f"Processing uploaded file: {file.filename} with schema {schema_class.__name__}")
        result, cache_hit = await processor.process(data, schema_class, route_key)
        if result is None:
            raise HTTPException(status_code=500, detail="Extraction failed")
        return result, cache_hit
    finally:
        await file.close()

async def _process_url(request: ExtractURLRequest, processor: VLLMDocumentProcessor, schema_class: Type[BaseModel], route_key: str = "general"):
    logger.info(f"Processing URL: {request.url} with schema {schema_class.__name__}")
    result, cache_hit = await processor.process(request.url, schema_class, route_key)
    if result is None:
        raise HTTPException(status_code=500, detail="Extraction failed")
    return result, cache_hit

# --- Invoice Endpoints ---

@router.post("/invoice/file", response_model=InvoiceResponse)
async def extract_invoice_file(
    file: UploadFile = File(...),
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from uploaded invoice image file."""
    data, cache_hit = await _process_file(file, processor, InvoiceExtraction, route_key="invoice")
    return InvoiceResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

@router.post("/invoice/url", response_model=InvoiceResponse)
async def extract_invoice_url(
    request: ExtractURLRequest,
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from invoice image URL."""
    data, cache_hit = await _process_url(request, processor, InvoiceExtraction, route_key="invoice")
    return InvoiceResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

# --- ID Card Endpoints ---

@router.post("/id_card/file", response_model=IDCardResponse)
async def extract_id_card_file(
    file: UploadFile = File(...),
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from uploaded ID card image file."""
    data, cache_hit = await _process_file(file, processor, IDCardExtraction, route_key="id_card")
    return IDCardResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

@router.post("/id_card/url", response_model=IDCardResponse)
async def extract_id_card_url(
    request: ExtractURLRequest,
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from ID card image URL."""
    data, cache_hit = await _process_url(request, processor, IDCardExtraction, route_key="id_card")
    return IDCardResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

from fastapi.responses import StreamingResponse
import json

# --- General Document Endpoints ---

@router.post("/others/file", response_model=GeneralDocumentResponse)
async def extract_general_file(
    file: UploadFile = File(...),
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from general document image file."""
    data, cache_hit = await _process_file(file, processor, GeneralDocumentExtraction, route_key="general")
    return GeneralDocumentResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

@router.post("/others/url", response_model=GeneralDocumentResponse)
async def extract_general_url(
    request: ExtractURLRequest,
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """Extract information from general document image URL."""
    data, cache_hit = await _process_url(request, processor, GeneralDocumentExtraction, route_key="general")
    return GeneralDocumentResponse(success=True, data=data, metadata={"cache_hit": cache_hit})

# --- Multi-Page PDF Streaming Endpoint ---

@router.post("/pdf/stream")
async def extract_pdf_stream(
    file: UploadFile = File(...),
    doc_type: str = "general",
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """
    Stream page-by-page extractions for multi-page PDFs using Server-Sent Events (SSE).
    """
    pdf_bytes = await file.read()
    await file.close()

    schema_map = {
        "invoice": (InvoiceExtraction, "invoice"),
        "id_card": (IDCardExtraction, "id_card"),
        "general": (GeneralDocumentExtraction, "general"),
        "others": (GeneralDocumentExtraction, "general"),
    }
    schema_class, route_key = schema_map.get(doc_type.lower(), (GeneralDocumentExtraction, "general"))

    async def event_generator():
        async for payload in processor.process_pdf_stream(pdf_bytes, schema_class, route_key=route_key):
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# --- Dynamic Custom Schema Endpoints ---

from fastapi import Form
from src.schemas.custom import ExtractCustomURLRequest, CustomDocumentResponse, build_dynamic_pydantic_model


@router.post("/custom/file", response_model=CustomDocumentResponse)
async def extract_custom_file(
    file: UploadFile = File(...),
    custom_schema: str = Form(..., description="JSON string specifying fields/schema to extract"),
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """
    Extract structured data using a dynamic JSON schema passed at runtime via form data.
    """
    try:
        schema_dict = json.loads(custom_schema)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid custom_schema: {str(exc)}")

    dynamic_schema = build_dynamic_pydantic_model(schema_dict)
    data, cache_hit = await _process_file(file, processor, dynamic_schema, route_key="general")
    return CustomDocumentResponse(success=True, data=data, metadata={"cache_hit": cache_hit})


@router.post("/custom/url", response_model=CustomDocumentResponse)
async def extract_custom_url(
    request: ExtractCustomURLRequest,
    processor: VLLMDocumentProcessor = Depends(get_vlm_processor)
):
    """
    Extract structured data using a dynamic JSON schema passed in request body.
    """
    dynamic_schema = build_dynamic_pydantic_model(request.schema_dict)
    data, cache_hit = await _process_url(
        ExtractURLRequest(url=request.url),
        processor,
        dynamic_schema,
        route_key="general"
    )
    return CustomDocumentResponse(success=True, data=data, metadata={"cache_hit": cache_hit})
