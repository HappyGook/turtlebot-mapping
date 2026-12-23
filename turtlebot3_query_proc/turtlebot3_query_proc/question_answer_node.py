"""Answer OCR text and publish results at their landmark positions."""

import json
import math
from pathlib import Path
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
import yaml

from turtlebot3_query_proc.bind_llm import (
    DEFAULT_API_KEY_FILE, DEFAULT_MODEL, DEFAULT_NUM_CTX, DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_HOST, DEFAULT_OPENAI_BASE_URL, DEFAULT_REQUEST_TIMEOUT_S,
    LLMRequestError, LLMTimeoutError, ask_llm, is_no_question)


class QuestionAnswerNode(Node):
    """Answer each text landmark once without blocking ROS callbacks."""

    def __init__(self):
        super().__init__('question_answer_node')
        self.declare_parameter('model', DEFAULT_MODEL)
        self.declare_parameter('llm_backend', 'ollama')
        self.declare_parameter('ollama_host', DEFAULT_OLLAMA_HOST)
        self.declare_parameter('openai_base_url', DEFAULT_OPENAI_BASE_URL)
        self.declare_parameter('think', False)
        self.declare_parameter('num_predict', DEFAULT_NUM_PREDICT)
        self.declare_parameter('num_ctx', DEFAULT_NUM_CTX)
        self.declare_parameter('temperature', 0.1)
        self.declare_parameter(
            'request_timeout_s', DEFAULT_REQUEST_TIMEOUT_S)
        self.declare_parameter('landmarks_topic', 'vision/landmarks_json')
        self.declare_parameter('landmarks_file', '')
        self.declare_parameter('api_key_file', DEFAULT_API_KEY_FILE)

        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._cache = {}
        self._pending = set()
        self._published = set()
        self._sources = {}

        self._answers_pub = self.create_publisher(String, 'qa/answers', 10)
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._markers_pub = self.create_publisher(
            MarkerArray, 'qa/answer_markers', marker_qos)
        self.create_subscription(
            String, self.get_parameter('landmarks_topic').value,
            self._on_landmarks, 10)

        landmarks_file = self.get_parameter('landmarks_file').value
        if landmarks_file:
            self._load_landmarks_file(landmarks_file)

    def _load_landmarks_file(self, file_name):
        path = Path(file_name).expanduser()
        try:
            document = yaml.safe_load(path.read_text(encoding='utf-8'))
            self._accept_document(document, 'file')
        except (OSError, ValueError, yaml.YAMLError) as exc:
            self.get_logger().error(
                f'Cannot load landmarks from {path}: {exc}')

    def _on_landmarks(self, msg):
        try:
            document = json.loads(msg.data)
            self._accept_document(document, 'topic')
        except (json.JSONDecodeError, ValueError) as exc:
            self.get_logger().warning(f'Invalid landmark data: {exc}')

    def _accept_document(self, document, source):
        if not isinstance(document, dict):
            raise ValueError('landmark data must be a mapping')
        frame = document.get('frame')
        landmarks = document.get('landmarks')
        if not isinstance(frame, str) or not frame:
            raise ValueError('landmark data must contain a frame')
        if not isinstance(landmarks, list):
            raise ValueError('landmark data must contain a landmarks list')

        text_landmarks = []
        for index, landmark in enumerate(landmarks):
            if not isinstance(landmark, dict):
                raise ValueError(f'landmark {index} must be a mapping')
            if landmark.get('kind') != 'text':
                continue
            landmark_id = landmark.get('id')
            label = landmark.get('label')
            x, y = landmark.get('x'), landmark.get('y')
            if (not isinstance(landmark_id, int)
                    or isinstance(landmark_id, bool)):
                raise ValueError(f'text landmark {index} has an invalid id')
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f'text landmark {index} has an invalid label')
            invalid_coordinates = any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in (x, y))
            if invalid_coordinates:
                raise ValueError(
                    f'text landmark {index} has invalid coordinates')
            text_landmarks.append({
                'id': landmark_id,
                'label': label.strip(),
                'x': float(x),
                'y': float(y),
            })

        questions_to_start = []
        with self._lock:
            self._sources[source] = (frame, text_landmarks)
            for landmark in text_landmarks:
                question = landmark['label']
                key = self._question_key(question)
                if key not in self._cache and key not in self._pending:
                    self._pending.add(key)
                    questions_to_start.append((key, question))

        self._publish_answers()
        model = self.get_parameter('model').value
        api_key_file = self.get_parameter('api_key_file').value
        llm_options = {
            'backend': self.get_parameter('llm_backend').value,
            'ollama_host': self.get_parameter('ollama_host').value,
            'openai_base_url': self.get_parameter('openai_base_url').value,
            'think': self.get_parameter('think').value,
            'num_predict': self.get_parameter('num_predict').value,
            'num_ctx': self.get_parameter('num_ctx').value,
            'temperature': self.get_parameter('temperature').value,
            'request_timeout_s': self.get_parameter(
                'request_timeout_s').value,
        }
        for key, question in questions_to_start:
            threading.Thread(
                target=self._answer_question,
                args=(key, question, model, api_key_file, llm_options),
                name=f'question-answer-{key[:24]}',
                daemon=True).start()

    @staticmethod
    def _question_key(question):
        return ' '.join(question.split()).casefold()

    def _answer_question(
            self, key, question, model, api_key_file, llm_options=None):
        try:
            self.get_logger().info(
                f'Starting LLM processing for question: {question}')
            answer = ask_llm(
                question, model, api_key_file, **(llm_options or {}))
        except LLMTimeoutError:
            timeout = (llm_options or {}).get(
                'request_timeout_s', DEFAULT_REQUEST_TIMEOUT_S)
            self.get_logger().warning(
                f'Weiß ich gerade nicht. Anfrage nach {timeout:g}s '
                f'abgebrochen: {question!r}')
            with self._lock:
                self._cache[key] = None
        except (LLMRequestError, OSError, ValueError) as exc:
            self.get_logger().error(f'Could not answer {question!r}: {exc}')
            with self._lock:
                self._cache[key] = None
        else:
            no_question = is_no_question(answer)
            with self._lock:
                self._cache[key] = None if no_question else answer
            if not no_question:
                self.get_logger().info(
                    f'Question: {question} | Answer: {answer}')
        finally:
            with self._lock:
                self._pending.discard(key)

        if not self._stopping.is_set():
            self._publish_answers()

    def _publish_answers(self):
        with self._lock:
            sources = list(self._sources.items())
            cache = dict(self._cache)
            reports = []
            marker_items = []
            for source, (frame, landmarks) in sources:
                for landmark in landmarks:
                    key = self._question_key(landmark['label'])
                    answer = cache.get(key)
                    if not answer:
                        continue
                    marker_items.append((source, frame, landmark, answer))
                    publication_key = (source, landmark['id'], key)
                    if publication_key not in self._published:
                        self._published.add(publication_key)
                        reports.append({
                            'landmark_id': landmark['id'],
                            'question': landmark['label'],
                            'answer': answer,
                            'frame': frame,
                            'x': landmark['x'],
                            'y': landmark['y'],
                        })

        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for source, frame, landmark, answer in marker_items:
            marker = Marker()
            marker.header.frame_id = frame
            marker.ns = f'qa_answers_{source}'
            marker.id = landmark['id']
            marker.type = Marker.TEXT_VIEW_FACING
            marker.action = Marker.ADD
            marker.pose.position.x = landmark['x']
            marker.pose.position.y = landmark['y']
            marker.pose.position.z = 0.3
            marker.pose.orientation.w = 1.0
            marker.text = f"Q: {landmark['label']}\nA: {answer}"
            marker.scale.z = 0.15
            marker.color.r = 0.2
            marker.color.g = 1.0
            marker.color.b = 0.4
            marker.color.a = 1.0
            markers.markers.append(marker)
        self._markers_pub.publish(markers)

        for report in reports:
            self._answers_pub.publish(String(data=json.dumps(
                report, ensure_ascii=False)))

    def stop_workers(self):
        """Prevent worker threads from publishing after node shutdown."""
        self._stopping.set()


def main(args=None):
    """Run the question-answer node."""
    rclpy.init(args=args)
    node = QuestionAnswerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_workers()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
