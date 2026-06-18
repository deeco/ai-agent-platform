from src.platform.registry.schema import PermissionLevel
from typing import Callable


PolicyRule = Callable[[str, PermissionLevel, str, dict], tuple[bool, str]]


def _block_destructive(tool_name, permission, caller, inputs):
    if permission == PermissionLevel.DESTRUCTIVE:
        return False, "destructive tools require explicit human approval"
    return True, ""


def _block_write_for_readonly(tool_name, permission, caller, inputs):
    if permission == PermissionLevel.WRITE and "readonly" in caller:
        return False, f"caller '{caller}' does not have write permission"
    return True, ""


RULES_DEFAULT: list[PolicyRule] = [
    _block_destructive,
    _block_write_for_readonly,
]
