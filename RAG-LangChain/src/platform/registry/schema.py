from enum import Enum
from pydantic import BaseModel, field_validator


class PermissionLevel(str, Enum):
    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"
    DESTRUCTIVE = "destructive"


class ToolDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    description: str
    permission: PermissionLevel
    allowed_callers: list[str] = []
    requires_approval: bool = False

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Tool name cannot be empty")
        return v
