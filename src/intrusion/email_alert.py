import base64
import os
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]
CREDENTIALS_FILE = PROJECT_ROOT / "credentials.json"
TOKEN_FILE = PROJECT_ROOT / "token.json"


def get_gmail_service():
    if not CREDENTIALS_FILE.is_file():
        raise FileNotFoundError(
            f"OAuth credentials not found: {CREDENTIALS_FILE}"
        )

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)


def _send_detection_email(subject, body, image_path=None):
    """Shared Gmail sender used by the separate alert types."""
    sender = os.getenv("ALERT_EMAIL_SENDER")
    recipients = [
        address.strip()
        for address in os.getenv("ALERT_EMAIL_RECIPIENT", "").split(",")
        if address.strip()
    ]

    if not sender or not recipients:
        raise ValueError(
            "Set ALERT_EMAIL_SENDER and ALERT_EMAIL_RECIPIENT in .env"
        )

    message = EmailMessage()
    message["To"] = ", ".join(recipients)
    message["From"] = sender
    message["Subject"] = subject
    message.set_content(body)

    if image_path:
        image_file = Path(image_path)
        if not image_file.is_file():
            raise FileNotFoundError(f"Snapshot not found: {image_file}")

        message.add_attachment(
            image_file.read_bytes(),
            maintype="image",
            subtype="jpeg",
            filename=image_file.name,
        )

    encoded_message = base64.urlsafe_b64encode(
        message.as_bytes()
    ).decode("utf-8")

    try:
        service = get_gmail_service()
        result = (
            service.users()
            .messages()
            .send(
                userId="me",
                body={"raw": encoded_message},
            )
            .execute()
        )
        print(f"Email accepted by Gmail API. Message ID: {result['id']}")
        return result

    except HttpError as error:
        status = getattr(error.resp, "status", "unknown")
        try:
            details = error.content.decode("utf-8", errors="replace")
        except Exception:
            details = "Could not read error details"

        raise RuntimeError(
            f"Gmail API failed with HTTP status {status}: {details}"
        ) from None


def send_wildlife_alert(animal_name, confidence, image_path=None):
    """Send the wildlife-specific alert email."""
    return _send_detection_email(
        subject=f"WILDLIFE INTRUSION ALERT: {animal_name}",
        body=(
            "WILDLIFE DETECTED by LiveStock AI Monitoring.\n\n"
            f"Animal: {animal_name}\n"
            f"Detection confidence: {confidence:.1%}\n\n"
            "A webcam snapshot is attached to this email.\n"
            "Please check the monitored area and follow your wildlife "
            "response procedure."
        ),
        image_path=image_path,
    )


def send_unknown_animal_alert(animal_name, confidence, image_path=None):
    """Send a separate alert for unregistered or unrecognized animals."""
    return _send_detection_email(
        subject=f"UNKNOWN ANIMAL ALERT: {animal_name}",
        body=(
            "UNKNOWN ANIMAL DETECTED by LiveStock AI Monitoring.\n\n"
            f"Animal / model label: {animal_name}\n"
            f"Detection confidence: {confidence:.1%}\n\n"
            "The animal is not registered or its species could not be "
            "recognized by the current species model.\n"
            "A webcam snapshot is attached. Please review and identify "
            "the animal."
        ),
        image_path=image_path,
    )


class EmailAlertService:
    """Compatibility wrapper for restricted-zone email alerts."""

    def send_alert(self, subject, message):
        sender = os.getenv("ALERT_EMAIL_SENDER")
        recipients = [
            address.strip()
            for address in os.getenv("ALERT_EMAIL_RECIPIENT", "").split(",")
            if address.strip()
        ]

        if not sender or not recipients:
            raise ValueError(
                "Set ALERT_EMAIL_SENDER and ALERT_EMAIL_RECIPIENT in .env"
            )

        email = EmailMessage()
        email["To"] = ", ".join(recipients)
        email["From"] = sender
        email["Subject"] = subject
        email.set_content(message)

        encoded_message = base64.urlsafe_b64encode(
            email.as_bytes()
        ).decode("utf-8")

        try:
            service = get_gmail_service()
            result = (
                service.users()
                .messages()
                .send(
                    userId="me",
                    body={"raw": encoded_message},
                )
                .execute()
            )
            print(f"Alert email sent. Message ID: {result['id']}")
            return result

        except HttpError as error:
            status = getattr(error.resp, "status", "unknown")
            raise RuntimeError(
                f"Gmail API failed with HTTP status {status}"
            ) from error
