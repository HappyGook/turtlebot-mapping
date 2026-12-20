import rclpy, threading
from rclpy.node import Node
from std_msgs.msg import String

class QuestionAnswerNode(Node):
    def __init__(self):
        super().__init__("question_answer_node")
        self.declare_parameter("model", "meta-llama-3.1-8b-instruct")
        self.cache: dict[str, str] = {}
        self.pending: set[str] = set()
        self.sub = self.create_subscription(String, "landmarks/text", self.on_text, 10)
        self.pub = self.create_publisher(String, "qa/answers", 10)

    def on_text(self, msg: String):
        text = msg.data
        if text in self.cache or text in self.pending:
            return
        self.pending.add(text)
        threading.Thread(target=self._worker, args=(text,), daemon=True).start()

    def _worker(self, text: str):
        try:
            answer = ask_llm(text, self.get_parameter("model").value)
        except Exception as e:
            self.get_logger().warn(f"LLM-Fehler: {e}")
            self.pending.discard(text)
            return
        self.cache[text] = answer
        self.pending.discard(text)
        if answer != "KEINE_FRAGE":
            self.pub.publish(String(data=f"{text} -> {answer}"))
            self.get_logger().info(f"Frage: {text} | Antwort: {answer}")