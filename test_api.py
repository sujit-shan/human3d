import requests, time

t0 = time.time()
print("Sending test image to /api/measure/photo with Cross-Validation Engine...")
with open('sam-3d-body/test_sample.jpg', 'rb') as f:
    resp = requests.post(
        'http://localhost:8000/api/measure/photo',
        files={'file': ('test.jpg', f, 'image/jpeg')},
        data={'known_height': '173.0', 'detect_ref': 'true'}
    )
elapsed = time.time() - t0

print(f'\nInference & Validation completed in: {elapsed:.1f}s')
print(f'HTTP Status: {resp.status_code}')
data = resp.json()
print(f'Success: {data.get("success")}')

if data.get('measurements'):
    val_info = data.get('validation', {})
    print(f"\nCalibration Source: {val_info.get('calibration_source')}")
    print(f"Gatekeeper Status : {val_info.get('gatekeeper_status')}")
    if val_info.get('corrections_applied'):
        print(f"Corrections Applied: {val_info.get('corrections_applied')}")
        
    print("\nValidated Measurements:")
    for k, v in data['measurements'].items():
        st = val_info.get('detailed_report', {}).get(k, {}).get('status', 'VERIFIED')
        print(f'  {k:28s}: {v:6.1f} cm [{st}]')
else:
    print(f'Message: {data.get("message")}')
