"""폰 명령을 메인 루프에 넘기고 처리 결과를 MQTT로 발행한다."""

import json
import logging
import os
from pathlib import Path
from threading import Event

import paho.mqtt.client as mqtt


connected = False
_client = None
_subscription_ready = False
_startup_result = Event()
_log = logging.getLogger(__name__)


def start(on_cmd, *, config=None):
    """백그라운드에서 브로커에 연결한다. on_cmd는 명령 문자열을 받는다."""
    global _client
    if _client is not None:
        return

    if config is None:
        config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    settings = config.get("mqtt", {})
    command_topic = config["mqtt_topics"]["cmd"]
    user = settings.get("user", "cube")
    password = os.getenv("CUBE_MQTT_PASS")
    _startup_result.clear()
    if not isinstance(command_topic, str) or not command_topic or any(c in command_topic for c in "+#\0"):
        _log.warning("MQTT: mqtt_topics.cmd에 와일드카드 없는 명령 토픽을 설정하세요.")
        _startup_result.set()
        return
    if user and not password:
        _log.warning("MQTT: CUBE_MQTT_PASS 환경 변수에 브로커 비밀번호를 설정하세요.")
        _startup_result.set()
        return

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, protocol=mqtt.MQTTv311)
    if user:
        client.username_pw_set(user, password)

    def on_connect(client, userdata, flags, reason_code, properties):
        global connected
        connected = not reason_code.is_failure
        if not connected:
            _log.warning("MQTT 연결 실패: %s", reason_code)
            _startup_result.set()
            return

        result, _ = client.subscribe(command_topic)
        if result != mqtt.MQTT_ERR_SUCCESS:
            _log.warning("MQTT 구독 요청 실패 (%s): %s", command_topic, mqtt.error_string(result))
            _startup_result.set()

    def on_subscribe(client, userdata, mid, reason_codes, properties):
        global _subscription_ready
        _subscription_ready = len(reason_codes) == 1 and not reason_codes[0].is_failure
        if not _subscription_ready:
            _log.warning("MQTT 브로커가 명령 구독을 승인하지 않았습니다 (%s).", command_topic)
        _startup_result.set()

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        global connected, _subscription_ready
        connected = False
        _subscription_ready = False
        _startup_result.clear()

    def on_message(client, userdata, message):
        if message.topic != command_topic or message.retain:
            return
        try:
            command = message.payload.decode("utf-8").strip()
        except UnicodeDecodeError:
            _log.warning("MQTT: UTF-8로 읽을 수 없는 명령을 건너뜁니다.")
            return
        if command:
            on_cmd(command)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_subscribe = on_subscribe
    client.on_message = on_message
    client.connect_async(settings.get("host", "127.0.0.1"), settings.get("port", 1883))
    _client = client
    client.loop_start()


def wait_ready(timeout):
    """초기 점검에서 브로커가 명령 토픽 구독을 확인할 때까지 기다린다."""
    _startup_result.wait(timeout)
    return connected and _subscription_ready


def publish(topic, text):
    client = _client
    if client is None or not connected:
        _log.warning("MQTT 발행 실패 (%s): 브로커에 연결되지 않았습니다.", topic)
        return
    message = client.publish(topic, text, qos=0, retain=False)
    if message.rc != mqtt.MQTT_ERR_SUCCESS:
        _log.warning("MQTT 발행 실패 (%s): %s", topic, mqtt.error_string(message.rc))


def stop():
    global _client, connected, _subscription_ready
    if _client is not None:
        _client.disconnect()
        _client.loop_stop()
        _client = None
    connected = False
    _subscription_ready = False
    _startup_result.clear()
