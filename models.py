import math
from dataclasses import dataclass, field
from typing import List, Optional

EPS = 1e-12

@dataclass
class Config:
    A: float = 500.0
    B: float = 1.0
    C: float = 2.0

    X: float = 128.0
    Y: float = 1.0
    Z: float = 2.0

    M: float = 24000.0
    K: float = 1000.0

    P: float = 10.0
    D: float = 0.5

    batch_func: str = "sqrt"  # или "cbrt"

    search_max_n: int = 32

    def batch_cost(self, n: int) -> float:
        if n <= 0:
            return 0.0
        if self.batch_func == "cbrt":
            return n ** (1.0 / 3.0)
        return math.sqrt(n)


@dataclass
class Request:
    request_id: int
    arrival_time: float
    num_images: int
    context_tokens: int
    generated_tokens: int

    accelerator_id: Optional[int] = None
    state: str = "WAITING"

    stage1_end: Optional[float] = None
    stage2_end: Optional[float] = None
    first_token_time: Optional[float] = None
    last_token_time: Optional[float] = None
    finish_time: Optional[float] = None

    generated_so_far: int = 0
    token_gaps: List[float] = field(default_factory=list)

    def preprocess_ttft(self) -> Optional[float]:
        if self.stage2_end is None:
            return None
        return self.stage2_end - self.arrival_time

    def total_ttft(self) -> Optional[float]:
        if self.first_token_time is not None:
            return self.first_token_time - self.arrival_time
        if self.stage2_end is not None:
            return self.stage2_end - self.arrival_time
        return None

    def max_token_gap(self) -> float:
        return max(self.token_gaps) if self.token_gaps else 0.0

    def next_decode_deadline(self, cfg: Config) -> float:
        base = self.stage2_end if self.last_token_time is None else self.last_token_time
        return base + cfg.D


@dataclass
class Task:
    kind: str 
    request_ids: List[int]
    start_time: float
    end_time: float
    decode_steps: int = 1 


@dataclass
class Accelerator:
    accelerator_id: int
    current_task: Optional[Task] = None
    stage1_done_queue: List[int] = field(default_factory=list)
    generating: List[int] = field(default_factory=list) 