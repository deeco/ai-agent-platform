from dataclasses import dataclass
from src.platform.registry.schema import PermissionLevel
from src.platform.policy.rules import PolicyRule


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""


class PolicyEngine:
    def __init__(self, rules: list[PolicyRule]):
        self._rules = rules

    def evaluate(
        self,
        tool_name: str,
        permission: PermissionLevel,
        caller: str,
        inputs: dict,
    ) -> PolicyDecision:
        for rule in self._rules:
            allowed, reason = rule(tool_name, permission, caller, inputs)
            if not allowed:
                return PolicyDecision(allowed=False, reason=reason)
        return PolicyDecision(allowed=True)
