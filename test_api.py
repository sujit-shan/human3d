import requests, time

t0 = time.time()
with open('sam-3d-body/test_sample.jpg', 'rb') as f:
    resp = requests.post('http://localhost:8000/api/measure/photo', files={'file': ('test.jpg', f, 'image/jpeg')})
elapsed = time.time() - t0

print(f'Elapsed: {elapsed:.1f}s')
print(f'Status: {resp.status_code}')
data = resp.json()
print(f'Success: {data.get("success")}')
if data.get('measurements'):
    for k, v in data['measurements'].items():
        print(f'  {k}: {v}')
else:
    print(f'Message: {data.get("message")}')
