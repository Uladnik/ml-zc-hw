from lambda_function import lambda_handler
res = lambda_handler({"url": 
   "https://cdn1.ozone.ru/s3/multimedia-a/6680261638.jpg"
}, None)
print("\n".join(f"{k}: {v}" for k, v in res.items()))