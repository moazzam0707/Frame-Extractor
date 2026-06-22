import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np


def compute_dhash(frame, hash_size=8):
    """Compute a perceptual difference hash for duplicate detection."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    return resized[:, 1:] > resized[:, :-1]


def is_duplicate(hash1, hash2, threshold=5):
    """Return True if two dhashes are within the hamming distance threshold."""
    return np.count_nonzero(hash1 != hash2) <= threshold


def has_tiktok_watermark(frame):
    """Detect TikTok watermark by looking for the logo's signature
    cyan (#69C9D0) and red/pink (#EE1D52) note icon in the left 40% of the frame,
    plus checking for the white '@username' text band."""
    h, w = frame.shape[:2]
    roi = frame[:, : int(w * 0.4)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # --- 1. TikTok music-note logo: cyan + red/pink in close proximity ---
    cyan_mask = cv2.inRange(hsv, np.array([80, 60, 140]), np.array([100, 255, 255]))
    red_mask = cv2.inRange(hsv, np.array([160, 60, 140]), np.array([180, 255, 255]))

    cyan_px = cv2.countNonZero(cyan_mask)
    red_px = cv2.countNonZero(red_mask)

    if cyan_px >= 10 and red_px >= 10:
        # Dilate both masks then check overlap (spatial proximity)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
        overlap = cv2.bitwise_and(
            cv2.dilate(cyan_mask, kernel), cv2.dilate(red_mask, kernel)
        )
        if cv2.countNonZero(overlap) > 30:
            return True

    # --- 2. White "@username" text in the lower-left quadrant ---
    lower_left = hsv[int(h * 0.5) :, : int(w * 0.4)]
    white_mask = cv2.inRange(lower_left, np.array([0, 0, 200]), np.array([180, 40, 255]))
    white_ratio = cv2.countNonZero(white_mask) / max(lower_left.shape[0] * lower_left.shape[1], 1)
    if white_ratio > 0.015:
        # Cluster check: the text forms horizontal runs, not scattered noise
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        text_like = sum(1 for c in contours if cv2.boundingRect(c)[2] > 4 and cv2.boundingRect(c)[3] > 4)
        if text_like >= 3:
            return True

    return False


class FrameExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Frame Extractor")
        self.root.resizable(False, False)

        self.video_paths = []
        self.output_path = tk.StringVar()
        self.status_text = tk.StringVar(value="Select video file(s) to begin.")
        self.skip_dupes = tk.BooleanVar(value=True)
        self.skip_tiktok = tk.BooleanVar(value=True)
        self.extracting = False

        pad = {"padx": 10, "pady": 5}

        # Video file list
        tk.Label(root, text="Videos:").grid(row=0, column=0, sticky="ne", **pad)
        list_frame = tk.Frame(root)
        list_frame.grid(row=0, column=1, **pad)
        self.video_listbox = tk.Listbox(list_frame, width=48, height=5, selectmode=tk.EXTENDED)
        self.video_listbox.pack(side="left", fill="both")
        scrollbar = tk.Scrollbar(list_frame, command=self.video_listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.video_listbox.config(yscrollcommand=scrollbar.set)

        btn_frame = tk.Frame(root)
        btn_frame.grid(row=0, column=2, sticky="n", **pad)
        tk.Button(btn_frame, text="Add...", command=self.add_videos, width=8).pack(pady=2)
        tk.Button(btn_frame, text="Remove", command=self.remove_selected, width=8).pack(pady=2)
        tk.Button(btn_frame, text="Clear", command=self.clear_videos, width=8).pack(pady=2)

        # Output folder selection
        tk.Label(root, text="Output Folder:").grid(row=1, column=0, sticky="e", **pad)
        tk.Entry(root, textvariable=self.output_path, width=50).grid(row=1, column=1, **pad)
        tk.Button(root, text="Browse...", command=self.browse_output).grid(row=1, column=2, **pad)

        # Options
        ttk.Checkbutton(root, text="Remove duplicate frames", variable=self.skip_dupes).grid(
            row=2, column=0, columnspan=2, sticky="w", **pad
        )
        ttk.Checkbutton(root, text="Remove TikTok watermarked frames", variable=self.skip_tiktok).grid(
            row=3, column=0, columnspan=2, sticky="w", **pad
        )

        # Progress bar
        self.progress = ttk.Progressbar(root, length=400, mode="determinate")
        self.progress.grid(row=4, column=0, columnspan=3, **pad)

        # Status label
        tk.Label(root, textvariable=self.status_text, wraplength=450, justify="left").grid(
            row=5, column=0, columnspan=3, **pad
        )

        # Start button
        self.start_btn = tk.Button(root, text="Start Extraction", command=self.start_extraction)
        self.start_btn.grid(row=6, column=0, columnspan=3, pady=10)

    def add_videos(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select a Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm"),
                ("All files", "*.*"),
            ],
        )
        if path and path not in self.video_paths:
            self.video_paths.append(path)
            self.video_listbox.insert(tk.END, os.path.basename(path))
            self._update_default_output()

    def remove_selected(self):
        for idx in reversed(self.video_listbox.curselection()):
            self.video_paths.pop(idx)
            self.video_listbox.delete(idx)
        self._update_default_output()

    def clear_videos(self):
        self.video_paths.clear()
        self.video_listbox.delete(0, tk.END)
        self.output_path.set("")

    def _update_default_output(self):
        if not self.video_paths:
            return
        if len(self.video_paths) == 1:
            base = os.path.splitext(self.video_paths[0])[0]
            self.output_path.set(base + "_frames")
        else:
            parent = os.path.dirname(self.video_paths[0])
            self.output_path.set(os.path.join(parent, "extracted_frames"))

    def browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_path.set(path)

    def start_extraction(self):
        if self.extracting:
            return

        if not self.video_paths:
            messagebox.showerror("Error", "Please select at least one video file.")
            return
        output = self.output_path.get().strip()
        if not output:
            messagebox.showerror("Error", "Please select an output folder.")
            return

        self.extracting = True
        self.start_btn.config(state="disabled")
        threading.Thread(
            target=self._process_all,
            args=(list(self.video_paths), output, self.skip_dupes.get(), self.skip_tiktok.get()),
            daemon=True,
        ).start()

    def _update_status(self, text):
        self.root.after(0, lambda: self.status_text.set(text))

    def _update_progress(self, value):
        self.root.after(0, lambda v=value: self.progress.config(value=v))

    def _process_all(self, video_paths, output_folder, remove_dupes, remove_tiktok):
        os.makedirs(output_folder, exist_ok=True)
        total_saved = 0
        total_scanned = 0
        for i, vpath in enumerate(video_paths, 1):
            if not os.path.isfile(vpath):
                continue
            self._update_status(f"Video {i}/{len(video_paths)}: {os.path.basename(vpath)}")
            saved, scanned = self.extract_frames(vpath, output_folder, remove_dupes, remove_tiktok,
                                                  video_num=i, video_total=len(video_paths),
                                                  start_number=total_saved + 1)
            total_saved += saved
            total_scanned += scanned

        summary = f"All done! Saved {total_saved} frames from {len(video_paths)} video(s).\nOutput: {output_folder}"
        self._update_status(summary)
        self.root.after(0, lambda: messagebox.showinfo("Done!", summary))
        self.root.after(0, self._reset)

    def extract_frames(self, video_path, output_folder, remove_dupes, remove_tiktok,
                       video_num=1, video_total=1, start_number=1):
        os.makedirs(output_folder, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Error", f"Could not open: {video_path}"))
            return 0, 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.root.after(0, lambda: self.progress.config(maximum=total_frames))

        # If TikTok removal is on, sample the first frame to warn the user early
        tiktok_detected_on_first = False
        if remove_tiktok:
            self._update_status("Checking first frame for TikTok watermark...")
            ret, first_frame = cap.read()
            if ret:
                tiktok_detected_on_first = has_tiktok_watermark(first_frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind

        prev_hash = None
        saved = 0
        dupes_skipped = 0
        tiktok_skipped = 0
        read_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            skip = False

            # Duplicate check
            if remove_dupes:
                curr_hash = compute_dhash(frame)
                if prev_hash is not None and is_duplicate(prev_hash, curr_hash):
                    dupes_skipped += 1
                    skip = True
                prev_hash = curr_hash

            # TikTok check (sample every 15 frames for speed; first frame already checked)
            if not skip and remove_tiktok:
                if read_idx == 0:
                    is_tt = tiktok_detected_on_first
                elif read_idx % 15 == 0:
                    is_tt = has_tiktok_watermark(frame)
                else:
                    is_tt = tiktok_detected_on_first  # assume same as first until next sample
                if is_tt:
                    tiktok_skipped += 1
                    skip = True

            if not skip:
                filename = os.path.join(output_folder, f"{start_number + saved}.png")
                cv2.imwrite(filename, frame)
                saved += 1

            read_idx += 1

            if read_idx % 10 == 0 or read_idx == total_frames:
                parts = [f"FPS: {fps:.2f}", f"Scanned: {read_idx}/{total_frames}", f"Saved: {saved}"]
                if remove_dupes:
                    parts.append(f"Dupes skipped: {dupes_skipped}")
                if remove_tiktok:
                    parts.append(f"TikTok skipped: {tiktok_skipped}")
                self._update_status(" | ".join(parts))
                self._update_progress(read_idx)

        cap.release()

        self._update_progress(total_frames)

        prefix = f"[{video_num}/{video_total}] " if video_total > 1 else ""
        summary = f"{prefix}Saved {saved} of {read_idx} frames."
        if remove_dupes:
            summary += f" | Dupes removed: {dupes_skipped}"
        if remove_tiktok:
            summary += f" | TikTok removed: {tiktok_skipped}"
        self._update_status(summary)

        return saved, read_idx

    def _reset(self):
        self.extracting = False
        self.start_btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    FrameExtractorApp(root)
    root.mainloop()
