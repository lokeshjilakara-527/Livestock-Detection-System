
from src.intrusion.email_alert import EmailAlertService

service = EmailAlertService()

success = service.send_alert(
    subject="LiveStock - Test Alert",
    message=(
        "This is a test email from your LiveStock monitoring system.\n\n"
        "If you received this message, email alerts are configured."
    ),
)

print("Email test successful:", success)
