
from src.intrusion.email_alert import send_wildlife_alert

try:
    send_wildlife_alert("Wildlife Test", 0.95)
    print("Test email sent successfully.")
except Exception as error:
    print(f"Email test failed: {type(error).__name__}: {error}")
