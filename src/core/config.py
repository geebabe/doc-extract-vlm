from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "OCR API"
    VLLM_BASE_URL: str = "https://8000-01kqrdgejr2179p8rc37ev5p08.cloudspaces.litng.ai/v1"
    VLLM_MODEL_NAME: str = "Qwen/Qwen3-VL-2B-Instruct"
    VLLM_API_KEY: str = "none"
    
    OCR_LANG: str = "vi"
    OCR_VERSION: str = "PP-OCRv5"
    # Disabled by default: these sub-models use oneDNN kernels that require
    # input dimensions to be multiples of 32/64 and cause segfaults / broadcast
    # dimension mismatches on CPU with arbitrary image sizes.
    OCR_USE_DOC_ORIENTATION_CLASSIFY: bool = True
    OCR_USE_DOC_UNWARPING: bool = True
    OCR_USE_TEXTLINE_ORIENTATION: bool = True
    OCR_TEXT_REC_SCORE_THRESH: float = 0.5

    # Comma-separated route_keys for which PaddleOCR runs with document
    # unwarping + orientation classification enabled (for angled photos).
    # Keep empty for invoice/general to avoid CPU segfaults on arbitrary sizes.
    OCR_ENABLE_PREPROCESSING_ROUTES: str = "id_card"

    OCR_CONCURRENCY: int = 2   # max parallel PaddleOCR (GPU/CPU bound)
    VLM_CONCURRENCY: int = 4   # max parallel vLLM calls (network bound)

    # Debug: when enabled, write per-request OCR text, prompt, and raw VLM
    # response to DEBUG_DUMP_DIR so failures can be triaged offline.
    DEBUG_DUMP_ENABLED: bool = False
    DEBUG_DUMP_DIR: str = "debug_dumps"

    @field_validator("OCR_TEXT_REC_SCORE_THRESH", mode="before")
    @classmethod
    def clean_float(cls, v):
        if isinstance(v, str):
            return v.strip("'\"")
        return v
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
