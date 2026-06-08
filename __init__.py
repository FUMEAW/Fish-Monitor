import time
import cv2
import ncnn
import numpy as np


class CustomDetect:

    _instance = None

    def __init__(self, dir, img_size=640):
        import os
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False

        self.net.load_param(f"{dir}/model.ncnn.param")
        self.net.load_model(f"{dir}/model.ncnn.bin")

        # verify input/output blobs are accessible after load
        extractor = self.net.create_extractor()
        dummy = ncnn.Mat(640, 640, 3)
        ret_in = extractor.input("in0", dummy)
        if ret_in != 0:
            raise RuntimeError(
                "NCNN model load failed: input blob 'in0' not found. "
                "Check your model's param file for the correct input blob name."
            )
        ret_out, _ = extractor.extract("out0")
        if ret_out != 0:
            raise RuntimeError(
                "NCNN model load failed: output blob 'out0' not found. "
                "Check your model's param file for the correct output blob name."
            )

        self.img_size = img_size
        self.cap = None

    @classmethod
    def setup(cls, dir):
        cls._instance = cls(dir)

    @classmethod
    def _get_instance(cls):
        if cls._instance is None:
            raise RuntimeError("Make sure to call setup() first!!")
        return cls._instance

    @classmethod
    def run_process_image(cls, frame):
        return cls._get_instance().process_image(frame)

    @classmethod
    def run_process_video(cls, video_dir):
        return cls._get_instance().process_video_file(video_dir)

    @classmethod
    def run_camera_stream(cls):
        instance = cls._get_instance()
        instance.launch_camera()
        return instance.objects()

    def launch_camera(self):
        self.cap = cv2.VideoCapture(2)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam.")
        print("Camera launched!")

    def _preprocess(self, frame):
        h, w, _ = frame.shape
        resized = cv2.resize(frame, (self.img_size, self.img_size))
        mat_in = ncnn.Mat.from_pixels(
            resized, ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.img_size, self.img_size
        )
        mean_vals = []
        norm_vals = [1 / 255.0, 1 / 255.0, 1 / 255.0]
        mat_in.substract_mean_normalize(mean_vals, norm_vals)
        return mat_in, w, h

    def _infer(self, mat_in, orig_w, orig_h, conf_thresh=0.5, nms_thresh=0.45):
        extractor = self.net.create_extractor()
        extractor.input("in0", mat_in)
        ret, mat_out = extractor.extract("out0")

        if ret != 0:
            return []

        out_arr = np.array(mat_out)
        out_arr = np.squeeze(out_arr)

        if out_arr.shape[0] < out_arr.shape[1]:
            out_arr = out_arr.T

        boxes = []
        scores = []
        class_ids = []

        for row in out_arr:
            class_scores = row[4:]
            score = np.max(class_scores)
            if score >= conf_thresh:
                class_id = np.argmax(class_scores)
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                x1 = int((cx - w / 2) * orig_w / self.img_size)
                y1 = int((cy - h / 2) * orig_h / self.img_size)
                x2 = int((cx + w / 2) * orig_w / self.img_size)
                y2 = int((cy + h / 2) * orig_h / self.img_size)
                boxes.append([x1, y1, x2, y2])
                scores.append(float(score))
                class_ids.append(int(class_id))

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                detections.append({
                    "box": boxes[i],
                    "class": class_ids[i],
                    "score": scores[i]
                })
        return detections

    def objects(self):
        if self.cap is None:
            print("Launch camera first!")
            return

        next_check_time = 0.0
        last_change_time = time.time()
        is_high_fps_mode = False
        assigned_tracking_ids = set()

        while self.cap.isOpened():
            current_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            if not is_high_fps_mode:
                if current_time < next_check_time:
                    continue

            mat_in, orig_w, orig_h = self._preprocess(frame)
            detections = self._infer(mat_in, orig_w, orig_h)

            current_ids = set()
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                current_ids.add(hash((cx // 20, cy // 20, det["class"])))

            if not is_high_fps_mode:
                if len(current_ids) > 0:
                    is_high_fps_mode = True
                    last_change_time = current_time
                    assigned_tracking_ids = current_ids
                else:
                    next_check_time = current_time + 10.0
                    continue

            if is_high_fps_mode:
                if current_ids != assigned_tracking_ids:
                    last_change_time = current_time
                    assigned_tracking_ids = current_ids
                elif current_time - last_change_time > 3.0:
                    is_high_fps_mode = False
                    next_check_time = current_time + 10.0

            yield detections

        self.cap.release()

    def process_video_file(self, video_path):
        video_cap = cv2.VideoCapture(video_path)
        if not video_cap.isOpened():
            print(f"Error: Could not open {video_path}")
            return
        fps = video_cap.get(cv2.CAP_PROP_FPS)
        print(f"Processing {video_path} at {fps:.2f} FPS.")
        while video_cap.isOpened():
            ret, frame = video_cap.read()
            if not ret:
                break
            mat_in, orig_w, orig_h = self._preprocess(frame)
            yield self._infer(mat_in, orig_w, orig_h)
        video_cap.release()

    def process_image_file(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not open {image_path}")
            return []
        mat_in, orig_w, orig_h = self._preprocess(frame)
        return self._infer(mat_in, orig_w, orig_h)

    def process_image(self, frame):
        if frame is None:
            print("Error: No image provided.")
            return []
        mat_in, orig_w, orig_h = self._preprocess(frame)
        return self._infer(mat_in, orig_w, orig_h)
