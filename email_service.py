import smtplib
from email.mime.text import MIMEText

SENDER_EMAIL = "mdirfa987@gmail.com"
APP_PASSWORD = "qkxrofgnhogskvil"
RECEIVER_EMAIL = "irfanmdi346@gmail.com"

def send_email_alert(message):
    try:
        msg = MIMEText(message)
        msg["Subject"] = "⚠️ Power Quality Alert"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()

        print("📧 Email sent successfully")

    except Exception as e:
        print("❌ Email failed:", e)
