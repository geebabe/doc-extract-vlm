from pydantic import BaseModel, Field, create_model
from typing import Optional, Dict, Any, Type
from .base import BBoxField


class ExtractCustomURLRequest(BaseModel):
    url: str = Field(description="Public HTTP URL of document image or PDF page")
    schema_dict: Dict[str, Any] = Field(
        alias="schema",
        description="JSON Schema object or key-description mapping defining extraction targets"
    )


class CustomDocumentResponse(BaseModel):
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


def build_dynamic_pydantic_model(
    schema_dict: Dict[str, Any],
    model_name: str = "DynamicCustomExtraction"
) -> Type[BaseModel]:
    """
    Dynamically compile a runtime JSON Schema into a Pydantic model class
    where every target property is wrapped in a grounded BBoxField.

    Accepts standard JSON Schema:
    {
      "type": "object",
      "properties": {
        "hospital_name": {"type": "string", "description": "Name of hospital"},
        "total_amount": {"type": "number", "description": "Total bill amount"}
      }
    }
    Or simple key-description mapping:
    {
      "hospital_name": "Name of hospital",
      "total_amount": "Total bill amount"
    }
    """
    field_definitions: Dict[str, Any] = {}

    properties = schema_dict.get("properties", schema_dict)
    if not isinstance(properties, dict):
        properties = {}

    for key, val in properties.items():
        description = ""
        if isinstance(val, dict):
            description = val.get("description", val.get("title", f"Extracted value for {key}"))
        elif isinstance(val, str):
            description = val
        else:
            description = f"Extracted value for {key}"

        field_definitions[key] = (
            Optional[BBoxField],
            Field(default=None, description=description)
        )

    # Fallback field if schema is empty
    if not field_definitions:
        field_definitions["document_title"] = (
            Optional[BBoxField],
            Field(default=None, description="Title or header of document")
        )

    dynamic_model = create_model(model_name, **field_definitions)
    return dynamic_model
