import cv2
import numpy as np
from PIL import Image
from utils.coco_label_reader import coco_label_reader
from utils.non_max_suppression import non_max_suppression

PATH_TO_MODEL_WEIGHTS = "./data/faster_rcnn_inception_v2_coco.pb"
PATH_TO_GRAPH = "./data/faster_rcnn_inception_v2_coco_graph.pbtxt"
PATH_TO_LABELS = "./data/mscoco_label_map.pbtxt"


def _empty_detections():
    return np.zeros((0, 4), dtype=int), np.array([], dtype=object)


class ObjectDetector:
    _torch_model = None
    _torch_weights = None

    @staticmethod
    def _is_usable_graph(path):
        try:
            with open(path, "rb") as handle:
                header = handle.read(20)
            return header and not header.startswith(b"version https://git-lfs")
        except OSError:
            return False

    @classmethod
    def _torch_predict(cls, frame):
        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )

        if cls._torch_model is None:
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.35)
            model.eval()
            cls._torch_model = model
            cls._torch_weights = weights

        image = Image.fromarray(frame.astype("uint8"), "RGB")
        batch = [cls._torch_weights.transforms()(image)]
        with torch.no_grad():
            prediction = cls._torch_model(batch)[0]

        categories = cls._torch_weights.meta["categories"]
        height, width = frame.shape[:2]
        image_area = float(height * width)
        # Keep smaller/common scene objects that matter for VQA.
        prefer = {
            "person", "bicycle", "car", "motorcycle", "bus", "truck", "boat",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
            "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie",
            "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
            "baseball bat", "baseball glove", "skateboard", "surfboard",
            "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
            "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet",
            "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
            "microwave", "oven", "toaster", "sink", "refrigerator", "book",
            "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
        }
        boxes = []
        classes = []
        scores = []
        for box, label, score in zip(
            prediction["boxes"], prediction["labels"], prediction["scores"]
        ):
            score = float(score)
            name = categories[int(label)]
            if not name or name == "N/A":
                continue
            name = name.replace("_", " ")
            min_score = 0.4 if name in prefer else 0.55
            if score < min_score:
                continue
            left, top, right, bottom = [float(v) for v in box.tolist()]
            box_w = max(0.0, right - left)
            box_h = max(0.0, bottom - top)
            if box_w < 6 or box_h < 6:
                continue
            area_ratio = (box_w * box_h) / image_area
            if area_ratio > 0.93:
                continue
            # Drop tiny noisy boxes except for known small objects.
            if area_ratio < 0.0008 and name not in {
                "sports ball", "frisbee", "bird", "cup", "bottle", "cell phone",
            }:
                continue
            boxes.append([left, top, right, bottom])
            classes.append(name)
            scores.append(score)

        if not boxes:
            return _empty_detections()
        # Keep the model's own NMS; only suppress near-duplicates of the same class.
        return non_max_suppression(
            np.asarray(boxes),
            np.asarray(classes),
            probs=np.asarray(scores),
            overlapThresh=0.65,
        )

    @staticmethod
    def predict(frame):
        """
        predict objects in the frame
        :param frame: input image as numpy array
        :return: list of objects and bounding boxes [x0, y0, x1, y1]
        """
        if ObjectDetector._is_usable_graph(PATH_TO_MODEL_WEIGHTS):
            try:
                cv_net = cv2.dnn.readNetFromTensorflow(PATH_TO_MODEL_WEIGHTS, PATH_TO_GRAPH)
                labels = coco_label_reader(PATH_TO_LABELS)

                rows, cols, _ = frame.shape
                blob = cv2.dnn.blobFromImage(frame, size=(rows, cols), swapRB=True, crop=False)
                cv_net.setInput(blob)
                cv_out = cv_net.forward()
                boxes = []
                classes = []
                scores = []
                for detection in cv_out[0, 0, :, :]:
                    score = float(detection[2])
                    if score > 0.3:
                        left = detection[3] * cols
                        top = detection[4] * rows
                        right = detection[5] * cols
                        bottom = detection[6] * rows
                        class_ = int(detection[1])
                        if left > right:
                            left, right = right, left
                        if top > bottom:
                            top, bottom = bottom, top
                        boxes.append([left, top, right, bottom])
                        classes.append(labels[class_])
                        scores.append(score)
                if not boxes:
                    return _empty_detections()
                return non_max_suppression(
                    np.asarray(boxes),
                    np.asarray(classes),
                    probs=np.asarray(scores),
                )
            except cv2.error:
                pass

        return ObjectDetector._torch_predict(frame)
