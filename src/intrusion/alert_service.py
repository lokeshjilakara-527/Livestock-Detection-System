
"""Automated phone-call and optional siren alerts for LiveStock."""

import logging
import os
import time

import requests
from dotenv import load_dotenv
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse

load_dotenv()
logger = logging.getLogger(__name__)


class AlertService:
    def __init__(self):
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        self.from_number = os.getenv("TWILIO_FROM_NUMBER", "").strip()
        self.alert_number = os.getenv("ALERT_PHONE_NUMBER", "").strip()
        self.siren_webhook = os.getenv("SIREN_WEBHOOK_URL", "").strip()

        self.client = None
        if (
            self.account_sid.startswith("AC")
            and self.auth_token
            and "your_" not in self.auth_token.lower()
        ):
            self.client = Client(self.account_sid, self.auth_token)

        self.last_alert = {}
        self.cooldown_seconds = 60
        self.session = requests.Session()

    def make_call(self, message):
        """Place a phone call that speaks the supplied alert."""
        if not self.client or not self.from_number or not self.alert_number:
            logger.error("Voice calling is not fully configured.")
            return False

        voice = VoiceResponse()
        voice.say(message, language="en-IN")
        voice.pause(length=1)
        voice.say(
            "Please check the farm monitoring system immediately.",
            language="en-IN",
        )

        try:
            call = self.client.calls.create(
                to=self.alert_number,
                from_=self.from_number,
                twiml=str(voice),
                timeout=20,
            )
            logger.info("Call request submitted. SID: %s", call.sid)
            print(f"Call request submitted. SID: {call.sid}")
            print(f"Initial call status: {call.status}")
            return True
        except Exception:
            logger.exception("Could not submit the voice call.")
            return False

    def alert(self, event_key, message, activate_siren=False):
        """Send an alert with a cooldown for each event key."""
        now = time.time()
        previous = self.last_alert.get(event_key, 0)

        if now - previous < self.cooldown_seconds:
            logger.info("Alert suppressed by cooldown: %s", event_key)
            return False

        # Prevent repeated attempts during this process.
        self.last_alert[event_key] = now
        call_sent = self.make_call(message)

        siren_sent = False
        if activate_siren and self.siren_webhook:
            try:
                response = self.session.post(
                    self.siren_webhook,
                    json={"event": event_key, "message": message},
                    timeout=5,
                )
                response.raise_for_status()
                siren_sent = True
                logger.info("Siren webhook accepted the request.")
            except requests.RequestException:
                logger.exception("Siren webhook request failed.")

        return call_sent or siren_sent
