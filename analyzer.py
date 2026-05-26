import cv2
import numpy as np
import subprocess
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Callable, Optional


@dataclass
class HighlightMoment:
    timestamp: float
    score: float
    reasons: List[str] = field(default_factory=list)


class HighlightAnalyzer:
    """
    롤 방송 영상에서 하이라이트 구간을 자동 감지합니다.

    감지 방법:
    1. 오디오 스파이크 — 갑작스러운 음량 증가
    2. 화면 활동  — 프레임 간 변화량 (팀파이트 등)
    3. 킬 피드     — 화면 우측 상단 주황/빨간색 감지
    4. 멀티킬      — 화면 중앙 상단 골드 텍스트 감지
    """

    def __init__(self, sensitivity: float = 0.5):
        self.sensitivity = max(0.1, min(0.9, sensitivity))

    # ── Public API ──────────────────────────────────────────────────────

    def analyze(
        self,
        video_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[HighlightMoment]:
        def cb(p: float, msg: str):
            if progress_callback:
                progress_callback(p, msg)

        duration = self._get_duration(video_path)

        cb(0.0, "오디오 분석 중...")
        audio = self._analyze_audio(video_path, duration,
            lambda p, m: cb(p * 0.30, m))

        cb(0.30, "영상 분석 중...")
        video = self._analyze_video(video_path, duration,
            lambda p, m: cb(0.30 + p * 0.70, m))

        cb(1.0, "분석 완료")
        return self._merge(audio + video)

    def extract_clips(
        self,
        video_path: str,
        moments: List[HighlightMoment],
        output_dir: str,
        before_sec: float = 5.0,
        after_sec: float = 10.0,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[str]:
        os.makedirs(output_dir, exist_ok=True)
        stem = Path(video_path).stem
        saved: List[str] = []

        for i, m in enumerate(moments):
            if progress_callback:
                progress_callback(i / len(moments), f"클립 추출 중... ({i + 1}/{len(moments)})")

            start = max(0.0, m.timestamp - before_sec)
            out = os.path.join(output_dir, f"{stem}_hl_{i + 1:03d}_{int(m.timestamp)}s.mp4")
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{start:.3f}", "-i", video_path,
                "-t", f"{before_sec + after_sec:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                out,
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=300)
                if res.returncode == 0 and os.path.exists(out):
                    saved.append(out)
            except Exception:
                pass

        if progress_callback:
            progress_callback(1.0, f"추출 완료 — {len(saved)}개")
        return saved

    # ── Audio ───────────────────────────────────────────────────────────

    def _analyze_audio(self, video_path: str, duration: float = 0.0, progress_cb=None) -> List[HighlightMoment]:
        moments: List[HighlightMoment] = []
        try:
            sr = 22050
            win_samples = int(sr * 0.5)
            step_samples = int(sr * 0.1)
            chunk_bytes = sr * 30 * 2  # 30초씩 스트리밍 (int16 = 2 bytes)

            cmd = [
                "ffmpeg", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                "-f", "s16le", "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

            timestamps, rms_vals = [], []
            leftover = b""
            global_sample = 0

            while True:
                chunk = proc.stdout.read(chunk_bytes)
                data = leftover + chunk

                if len(data) < win_samples * 2:
                    if not chunk:
                        break
                    leftover = data
                    continue

                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                i = 0
                while i + win_samples <= len(samples):
                    rms_vals.append(float(np.sqrt(np.mean(samples[i:i + win_samples] ** 2))))
                    timestamps.append((global_sample + i) / sr)
                    i += step_samples

                leftover = data[i * 2:]
                global_sample += i

                if not chunk:
                    break

                if progress_cb and timestamps:
                    cur = timestamps[-1]
                    p = min(0.99, cur / duration) if duration > 0 else 0.0
                    suffix = f" / {self._fmt_ts(duration)}" if duration > 0 else ""
                    progress_cb(p, f"오디오 분석 중... {self._fmt_ts(cur)}{suffix}")

            proc.wait()

            if not rms_vals:
                return []

            arr = np.array(rms_vals)
            k = 3.0 - self.sensitivity * 2.0
            threshold = float(np.mean(arr) + k * np.std(arr))
            peak = float(arr.max())

            in_spike, best_i, best_rms = False, 0, 0.0
            for i, (ts, rms) in enumerate(zip(timestamps, rms_vals)):
                if rms > threshold:
                    if not in_spike:
                        in_spike, best_i, best_rms = True, i, rms
                    elif rms > best_rms:
                        best_i, best_rms = i, rms
                elif in_spike:
                    in_spike = False
                    score = min(1.0, (best_rms - threshold) / (peak - threshold + 1e-9)) * 0.45
                    moments.append(HighlightMoment(
                        timestamp=timestamps[best_i], score=score,
                        reasons=["오디오 스파이크"],
                    ))
        except Exception:
            pass
        return moments

    # ── Video ───────────────────────────────────────────────────────────

    def _analyze_video(self, video_path: str, duration: float = 0.0, progress_cb=None) -> List[HighlightMoment]:
        moments: List[HighlightMoment] = []
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        interval = max(1, int(fps * 0.2))  # sample ~5 fps

        face_cam_roi = self._detect_face_cam_roi(cap, fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        prev = None
        frame_idx = 0
        timestamps: List[float] = []
        act_scores: List[float] = []
        kf_scores: List[float] = []
        mk_scores: List[float] = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                ts = frame_idx / fps
                small = cv2.resize(frame, (640, 360))

                if prev is not None:
                    diff = cv2.absdiff(small, prev)
                    if face_cam_roi is not None:
                        diff[face_cam_roi] = 0
                    act = float(np.mean(diff) / 255.0)
                else:
                    act = 0.0
                kf = self._score_kill_feed(small)
                mk = self._score_multikill(small)

                timestamps.append(ts)
                act_scores.append(act)
                kf_scores.append(kf)
                mk_scores.append(mk)
                prev = small

                if progress_cb and len(timestamps) % 150 == 0:
                    p = frame_idx / total
                    suffix = f" / {self._fmt_ts(duration)}" if duration > 0 else ""
                    cam_tag = " [여캠 제외 중]" if face_cam_roi is not None else ""
                    progress_cb(p, f"영상 분석 중... {self._fmt_ts(ts)}{suffix}{cam_tag}")

            frame_idx += 1

        cap.release()
        if not timestamps:
            return []

        act_arr = self._smooth(np.array(act_scores), 10)
        kf_arr = np.array(kf_scores)
        mk_arr = np.array(mk_scores)
        k = 2.5 - self.sensitivity * 1.5

        def thr(a: np.ndarray) -> float:
            return float(np.mean(a) + k * np.std(a))

        at, kft, mkt = thr(act_arr), thr(kf_arr), thr(mk_arr)

        for i, ts in enumerate(timestamps):
            reasons: List[str] = []
            score = 0.0

            if act_arr[i] > at:
                mx = float(act_arr.max())
                reasons.append("화면 활동")
                score += min(1.0, (act_arr[i] - at) / (mx - at + 1e-9)) * 0.35

            if kf_arr[i] > kft and kf_arr[i] > 0.012:
                mx = float(kf_arr.max())
                reasons.append("킬 피드")
                score += min(1.0, (kf_arr[i] - kft) / (mx - kft + 1e-9)) * 0.65

            if mk_arr[i] > mkt and mk_arr[i] > 0.012:
                mx = float(mk_arr.max())
                reasons.append("멀티킬")
                score += min(1.0, (mk_arr[i] - mkt) / (mx - mkt + 1e-9)) * 0.90

            if reasons:
                moments.append(HighlightMoment(
                    timestamp=ts, score=min(1.0, score), reasons=reasons
                ))

        return moments

    # ── Detectors ───────────────────────────────────────────────────────

    def _score_kill_feed(self, frame: np.ndarray) -> float:
        """화면 우측 상단에서 킬 피드 색상(빨강/주황)을 감지합니다."""
        h, w = frame.shape[:2]
        roi = frame[0 : int(h * 0.45), int(w * 0.78) :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 빨강 (hue 0-10, 170-180) + 주황 (hue 10-22)
        m1 = cv2.inRange(hsv, np.array([0,   120, 100]), np.array([10,  255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 120, 100]), np.array([180, 255, 255]))
        m3 = cv2.inRange(hsv, np.array([10,  150, 150]), np.array([22,  255, 255]))
        mask = cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))

        total_px = roi.shape[0] * roi.shape[1]
        return float(np.count_nonzero(mask)) / total_px if total_px > 0 else 0.0

    def _score_multikill(self, frame: np.ndarray) -> float:
        """화면 중앙 상단에서 멀티킬 골드 텍스트를 감지합니다."""
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.08) : int(h * 0.30), int(w * 0.20) : int(w * 0.80)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 골드/노랑 (Double/Triple Kill 색상)
        gold = cv2.inRange(hsv, np.array([18, 150, 180]), np.array([42, 255, 255]))
        contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0

        max_area = max(cv2.contourArea(c) for c in contours)
        roi_area = roi.shape[0] * roi.shape[1]
        return float(max_area) / roi_area if roi_area > 0 else 0.0

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _detect_face_cam_roi(cap: cv2.VideoCapture, fps: float):
        """첫 1분을 샘플링해 피부톤이 가장 많은 코너를 여캠 영역으로 반환한다."""
        h, w = 360, 640
        ch, cw = int(h * 0.30), int(w * 0.25)
        corners = {
            "tl": (slice(0, ch),     slice(0, cw)),
            "tr": (slice(0, ch),     slice(w - cw, w)),
            "bl": (slice(h - ch, h), slice(0, cw)),
            "br": (slice(h - ch, h), slice(w - cw, w)),
        }
        skin_sum = {k: 0 for k in corners}
        interval = max(1, int(fps * 5))  # 5초 간격
        n, idx = 0, 0

        while n < 12:  # 최대 60초 분량
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval == 0:
                small = cv2.resize(frame, (w, h))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                s1 = cv2.inRange(hsv, np.array([0,   30, 80]), np.array([25,  170, 255]))
                s2 = cv2.inRange(hsv, np.array([155, 30, 80]), np.array([180, 170, 255]))
                skin = cv2.bitwise_or(s1, s2)
                for name, (rs, cs) in corners.items():
                    skin_sum[name] += int(np.count_nonzero(skin[rs, cs]))
                n += 1
            idx += 1

        if n == 0:
            return None
        px = ch * cw
        ratios = {k: v / (n * px) for k, v in skin_sum.items()}
        best = max(ratios, key=ratios.get)
        return corners[best] if ratios[best] >= 0.05 else None

    @staticmethod
    def _get_duration(video_path: str) -> float:
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", video_path],
                capture_output=True, text=True, timeout=30,
            )
            return float(res.stdout.strip())
        except Exception:
            return 0.0

    @staticmethod
    def _fmt_ts(sec: float) -> str:
        h, m, s = int(sec // 3600), int((sec % 3600) // 60), int(sec % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    @staticmethod
    def _smooth(arr: np.ndarray, window: int) -> np.ndarray:
        if len(arr) <= window:
            return arr
        return np.convolve(arr, np.ones(window) / window, mode="same")

    def _merge(self, moments: List[HighlightMoment]) -> List[HighlightMoment]:
        if not moments:
            return []
        moments.sort(key=lambda m: m.timestamp)

        gap = 4.0
        min_score = 0.05 + (1.0 - self.sensitivity) * 0.20

        groups: List[List[HighlightMoment]] = []
        cur = [moments[0]]
        for m in moments[1:]:
            if m.timestamp - cur[-1].timestamp <= gap:
                cur.append(m)
            else:
                groups.append(cur)
                cur = [m]
        groups.append(cur)

        merged: List[HighlightMoment] = []
        for group in groups:
            best = max(group, key=lambda m: m.score)
            all_reasons: List[str] = []
            for m in group:
                for r in m.reasons:
                    if r not in all_reasons:
                        all_reasons.append(r)
            total_score = min(1.0, sum(m.score for m in group))
            if total_score >= min_score:
                merged.append(HighlightMoment(
                    timestamp=best.timestamp,
                    score=total_score,
                    reasons=all_reasons,
                ))
        return merged
