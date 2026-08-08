from fastapi.testclient import TestClient
from src.main import app
from src.services.vlm_processor import VLLMDocumentProcessor
from unittest.mock import patch
import pytest

client = TestClient(app)

@pytest.fixture
def mock_processor():
    with patch.object(VLLMDocumentProcessor, 'process') as mock_process:
        yield mock_process

def test_extract_url(mock_processor):
    mock_response = {
        "invoice_number": {"value": "INV-123", "bounding_box": [100, 100, 200, 150]},
        "invoice_date": {"value": "15/03/2024", "bounding_box": [150, 100, 250, 150]},
        "vendor": {
            "name": {"value": "Acme Corp", "bounding_box": None},
            "address": {"value": None, "bounding_box": None},
            "tax_code": {"value": None, "bounding_box": None},
            "phone": {"value": None, "bounding_box": None},
        },
        "items": [],
        "total_amount": {"value": "1000.0", "bounding_box": [500, 500, 600, 550]},
        "currency": {"value": "VND", "bounding_box": None},
    }
    mock_processor.return_value = (mock_response, False)
    
    response = client.post("/extract/invoice/url", json={"url": "https://example.com/image.png"})
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["success"] is True
    assert res_data["data"]["invoice_number"] == mock_response["invoice_number"]
    assert res_data["data"]["total_amount"] == mock_response["total_amount"]

def test_extract_url_failure(mock_processor):
    mock_processor.return_value = (None, False)
    response = client.post("/extract/invoice/url", json={"url": "https://example.com/image.png"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Extraction failed"}

def test_extract_file(mock_processor):
    mock_response = {
        "invoice_number": {"value": "INV-123", "bounding_box": [100, 100, 200, 150]},
        "invoice_date": {"value": "15/03/2024", "bounding_box": [150, 100, 250, 150]},
        "vendor": {
            "name": {"value": "Acme Corp", "bounding_box": None},
            "address": {"value": None, "bounding_box": None},
            "tax_code": {"value": None, "bounding_box": None},
            "phone": {"value": None, "bounding_box": None},
        },
        "items": [],
        "total_amount": {"value": "1000.0", "bounding_box": [500, 500, 600, 550]},
        "currency": {"value": "VND", "bounding_box": None},
    }
    mock_processor.return_value = (mock_response, False)
    
    file_content = b"dummy file content"
    files = {"file": ("test.png", file_content, "image/png")}
    
    response = client.post("/extract/invoice/file", files=files)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["success"] is True
    assert res_data["data"]["invoice_number"] == mock_response["invoice_number"]


def test_pdf_stream_endpoint():
    with patch.object(VLLMDocumentProcessor, 'process_pdf_stream') as mock_stream:
        async def sample_gen(*args, **kwargs):
            yield {
                "event": "page_completed",
                "page": 1,
                "total": 1,
                "fields_extracted": 2,
                "data": {"title": {"value": "Test", "bounding_box": None}},
            }
        mock_stream.side_effect = sample_gen

        files = {"file": ("doc.pdf", b"%PDF-1.4 test", "application/pdf")}
        response = client.post("/extract/pdf/stream", files=files)
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert "page_completed" in response.text


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
