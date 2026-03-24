from typing import List, Optional
from models import Config, Request, Task, Accelerator, EPS

class Simulator:
    def __init__(self, requests: List[Request], cfg: Config, n_accelerators: int):
        self.cfg = cfg
        self.n_accelerators = n_accelerators

        self.requests = {
            r.request_id: Request(
                request_id=r.request_id,
                arrival_time=r.arrival_time,
                num_images=r.num_images,
                context_tokens=r.context_tokens,
                generated_tokens=r.generated_tokens,
            )
            for r in requests
        }
        self.trace = sorted(requests, key=lambda r: r.arrival_time)
        self.waiting_img: List[int] = []
        self.waiting_noimg: List[int] = []

        self.accelerators = [Accelerator(i) for i in range(n_accelerators)]
        self._acc_mem = [0.0] * n_accelerators
        self.fail_reason: str = "ok"

    def img_mem(self, req: Request) -> float:
        return req.num_images * self.cfg.X

    def ctx_mem(self, req: Request) -> float:
        return req.context_tokens * self.cfg.Y

    def gen_mem(self, req: Request) -> float:
        return req.generated_so_far * self.cfg.Z

    def resident_mem(self, acc: Accelerator) -> float:
        return self._acc_mem[acc.accelerator_id]

    def validate_requests(self) -> bool:
        for req in self.requests.values():
            s1_peak = self.img_mem(req)
            s2_peak = self.img_mem(req) + self.ctx_mem(req)
            gen_peak = self.ctx_mem(req) + req.generated_tokens * self.cfg.Z

            if s1_peak > self.cfg.M + EPS:
                self.fail_reason = (
                    f"req {req.request_id}: stage1 memory overflow "
                    f"({s1_peak:.3f} > {self.cfg.M:.3f})"
                )
                return False

            if s2_peak > self.cfg.M + EPS:
                self.fail_reason = (
                    f"req {req.request_id}: stage2 memory overflow "
                    f"({s2_peak:.3f} > {self.cfg.M:.3f})"
                )
                return False

            if gen_peak > self.cfg.M + EPS:
                self.fail_reason = (
                    f"req {req.request_id}: generation memory overflow "
                    f"({gen_peak:.3f} > {self.cfg.M:.3f})"
                )
                return False

        return True

    def select_for_stage1(self, acc: Accelerator, now: float) -> Optional[Task]:
        if acc.current_task is not None:
            return None

        resident = self.resident_mem(acc)
        selected = []
        used = 0.0
        total_images = 0

        for rid in self.waiting_img:
            req = self.requests[rid]
            mem = self.img_mem(req)
            if resident + used + mem <= self.cfg.M + EPS:
                selected.append(rid)
                used += mem
                total_images += req.num_images

        if not selected:
            return None

        dur = self.cfg.A * self.cfg.batch_cost(total_images) / self.cfg.K
        dur = max(dur, EPS)
        return Task("stage1", selected, now, now + dur)

    def select_for_stage2(self, acc: Accelerator, now: float) -> Optional[Task]:
        if acc.current_task is not None:
            return None

        resident = self.resident_mem(acc)
        s1_done_set = set(acc.stage1_done_queue)

        candidates = list(acc.stage1_done_queue) + list(self.waiting_noimg)
        candidates.sort(key=lambda rid: self.requests[rid].arrival_time)

        selected = []
        total_ctx = 0
        extra_peak = 0.0
        after_delta = 0.0

        for rid in candidates:
            req = self.requests[rid]
            img = self.img_mem(req) if rid in s1_done_set else 0.0
            ctx = self.ctx_mem(req)
            if resident + extra_peak + ctx > self.cfg.M + EPS:
                continue

            delta = ctx - img
            if resident + after_delta + delta > self.cfg.M + EPS:
                continue

            selected.append(rid)
            total_ctx += req.context_tokens
            extra_peak += ctx
            after_delta += delta

        if not selected:
            return None

        dur = self.cfg.B * self.cfg.batch_cost(total_ctx) / self.cfg.K
        dur = max(dur, EPS)
        return Task("stage2", selected, now, now + dur)

    def select_for_stage3(self, acc: Accelerator, now: float) -> Optional[Task]:
        if acc.current_task is not None or not acc.generating:
            return None

        resident = self.resident_mem(acc)
        candidates = sorted(
            acc.generating,
            key=lambda rid: self.requests[rid].next_decode_deadline(self.cfg)
        )

        batch = []
        for rid in candidates:
            next_size = len(batch) + 1
            step_time = self.cfg.C * self.cfg.batch_cost(next_size) / self.cfg.K
            peak_one_step = resident + next_size * self.cfg.Z

            if peak_one_step > self.cfg.M + EPS:
                break

            if step_time <= self.cfg.D + EPS or not batch:
                batch.append(rid)
            else:
                break

        if not batch:
            return None

        batch_size = len(batch)
        step_time = self.cfg.C * self.cfg.batch_cost(batch_size) / self.cfg.K
        step_time = max(step_time, EPS)

        # Обрабатываем Чанками: нужно batch_size == len(acc.generating) и найти min_remaining
        full_batch = (batch_size == len(acc.generating))
        decode_steps = 1

        if full_batch and step_time <= self.cfg.D + EPS:
            min_remaining = min(
                self.requests[rid].generated_tokens - self.requests[rid].generated_so_far
                for rid in batch
            )

            mem_per_step = batch_size * self.cfg.Z
            if mem_per_step <= EPS:
                max_steps_mem = min_remaining
            else:
                free_mem = self.cfg.M - resident
                max_steps_mem = int((free_mem + EPS) // mem_per_step)
                max_steps_mem = max(1, max_steps_mem)

            decode_steps = max(1, min(min_remaining, max_steps_mem))

        total_time = step_time * decode_steps
        task = Task("decode", batch, now, now + max(total_time, EPS))

        task = Task("decode", batch, now, now + max(total_time, EPS), decode_steps=decode_steps)
        return task

    def choose_task(self, acc: Accelerator, now: float) -> Optional[Task]:
        return (
            self.select_for_stage3(acc, now)
            or self.select_for_stage2(acc, now)
            or self.select_for_stage1(acc, now)
        )
    
    def start_task(self, acc: Accelerator, task: Task) -> None:
        selected = set(task.request_ids)

        if task.kind == "stage1":
            self.waiting_img = [rid for rid in self.waiting_img if rid not in selected]
            for rid in task.request_ids:
                self.requests[rid].accelerator_id = acc.accelerator_id

        elif task.kind == "stage2":
            acc.stage1_done_queue = [
                rid for rid in acc.stage1_done_queue if rid not in selected
            ]
            self.waiting_noimg = [
                rid for rid in self.waiting_noimg if rid not in selected
            ]
            for rid in task.request_ids:
                self.requests[rid].accelerator_id = acc.accelerator_id
        acc.current_task = task

    def complete_task(self, acc: Accelerator) -> None:
        task = acc.current_task
        if task is None:
            return

        end = task.end_time
        aid = acc.accelerator_id

        if task.kind == "stage1":
            for rid in task.request_ids:
                req = self.requests[rid]
                req.stage1_end = end
                req.state = "S1_DONE"
                acc.stage1_done_queue.append(rid)
                self._acc_mem[aid] += self.img_mem(req)

        elif task.kind == "stage2":
            for rid in task.request_ids:
                req = self.requests[rid]
                req.stage2_end = end
                self._acc_mem[aid] -= self.img_mem(req)
                self._acc_mem[aid] += self.ctx_mem(req)

                if req.generated_tokens == 0:
                    req.state = "DONE"
                    req.finish_time = end
                    self._acc_mem[aid] -= self.ctx_mem(req)
                else:
                    req.state = "GENERATING"
                    acc.generating.append(rid)

        elif task.kind == "decode":
            decode_steps = task.decode_steps
            step_time = (end - task.start_time) / decode_steps if decode_steps > 0 else 0.0

            finished = []
            for rid in task.request_ids:
                req = self.requests[rid]
                remaining = req.generated_tokens - req.generated_so_far
                steps_for_this = min(decode_steps, remaining)

                base = req.stage2_end if req.last_token_time is None else req.last_token_time
                for s in range(steps_for_this):
                    token_end = task.start_time + step_time * (s + 1)
                    gap = token_end - base
                    req.token_gaps.append(gap)
                    base = token_end
                    if req.first_token_time is None:
                        req.first_token_time = token_end

                req.generated_so_far += steps_for_this

                if steps_for_this > 0:
                    req.last_token_time = task.start_time + step_time * steps_for_this
                    self._acc_mem[aid] += steps_for_this * self.cfg.Z

                if req.generated_so_far >= req.generated_tokens:
                    req.state = "DONE"
                    req.finish_time = req.last_token_time
                    finished.append(rid)
                    self._acc_mem[aid] -= (
                        self.ctx_mem(req) + self.gen_mem(req)
                    )

            if finished:
                finished_set = set(finished)
                acc.generating = [
                    rid for rid in acc.generating if rid not in finished_set
                ]

        acc.current_task = None

    def enqueue_arrivals(self, current_time: float, next_idx: int) -> int:

        while (
            next_idx < len(self.trace)
            and self.trace[next_idx].arrival_time <= current_time + EPS
        ):
            rid = self.trace[next_idx].request_id
            req = self.requests[rid]

            if req.num_images > 0:
                self.waiting_img.append(rid)
            else:
                self.waiting_noimg.append(rid)

            next_idx += 1

        return next_idx

    def complete_finished_tasks(self, current_time: float) -> None:
        for acc in self.accelerators:
            if acc.current_task and acc.current_task.end_time <= current_time + EPS:
                self.complete_task(acc)

    def schedule_now(self, current_time: float) -> bool:
        progressed = False
        made_progress = True

        while made_progress:
            made_progress = False

            for acc in self.accelerators:
                if acc.current_task is not None:
                    continue

                task = self.choose_task(acc, current_time)
                if task is None:
                    continue

                self.start_task(acc, task)
                made_progress = True
                progressed = True

        return progressed

    def has_work(self, next_idx: int) -> bool:
        if next_idx < len(self.trace):
            return True

        if self.waiting_img or self.waiting_noimg:
            return True

        for acc in self.accelerators:
            if acc.current_task is not None:
                return True
            if acc.stage1_done_queue or acc.generating:
                return True

        return False

    def next_event_time(self, current_time: float, next_idx: int) -> Optional[float]:
        times = []
        if next_idx < len(self.trace):
            t = self.trace[next_idx].arrival_time
            if t > current_time + EPS:
                times.append(t)
        for acc in self.accelerators:
            if acc.current_task and acc.current_task.end_time > current_time + EPS:
                times.append(acc.current_task.end_time)

        return min(times) if times else None

    def run(self) -> bool:
        if not self.validate_requests():
            return False
        
        current_time = 0.0
        next_idx = 0
        while self.has_work(next_idx):
            next_idx = self.enqueue_arrivals(current_time, next_idx)
            self.complete_finished_tasks(current_time)
            progressed = self.schedule_now(current_time)
            if not self.has_work(next_idx):
                return True
            next_time = self.next_event_time(current_time, next_idx)
            if next_time is None:
                if progressed:
                    continue
                self.fail_reason = "deadlock: no future events"
                return False

            current_time = next_time

        return True

    def sla_ok(self) -> bool:
        for req in self.requests.values():
            p = req.preprocess_ttft()
            if p is None or p > self.cfg.P + EPS:
                return False

            if req.max_token_gap() > self.cfg.D + EPS:
                return False

        return True