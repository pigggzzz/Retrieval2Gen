from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    local_id: int
    text: str


@dataclass(frozen=True)
class RankRequest:
    query: str
    candidates: tuple[Candidate, ...]


@dataclass
class RankResult:
    ids: list[int]
    scores: dict[int, float] | None
    valid: bool
    request_key: str = ""
    error_code: str | None = None


@dataclass
class RewriteResult:
    text: str
    valid: bool
    request_key: str = ""
    error_code: str | None = None
