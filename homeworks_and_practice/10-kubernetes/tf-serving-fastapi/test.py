import requests
url = "http://127.0.0.1:8080/predict"
data = {"url": "https://cdn1.ozone.ru/s3/multimedia-a/6680261638.jpg"}
resp = requests.post(url, json=data, timeout=20)
print("Status:", resp.status_code)
print("Body:", repr(resp.text))