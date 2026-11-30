
from src.intrusion.alert_service import AlertService

service = AlertService()

result = service.make_call(
    "This is a test call from the LiveStock farm monitoring system."
)

print("Call request accepted:", result)
