# 📐 Human3D Body Measurements Reference & Benchmark Documentation
*Ground-truth dataset: `sujit2006/body-measurements-dataset-bucket` & Amazon BodyM Test Suite*

---

## 📊 1. Executive Benchmark Summary (Tested Subjects)

The following master comparison table aligns model predictions against dataset ground-truth with empirical accuracy:

| Subject & Profile | Front Photo | Height (cm)<br><sub>Truth / Model</sub> | Shoulder (cm)<br><sub>Truth / Model</sub> | Waist (cm)<br><sub>Truth / Model</sub> | Arm Length (cm)<br><sub>Truth / Model</sub> | Leg Outseam (cm)<br><sub>Truth / Model</sub> | Avg Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Subject 1**<br>Female · 33y · 64kg<br>*(Anatomical Placement Pipeline)* | <img src="./static/samples/sujit_dataset/1/front_img.jpg" width="70" style="border-radius:4px;" alt="Sub 1"/> | **157.0** / 157.0 | **44.0** / 43.0 | **79.0** / 79.1 | **55.0** / 56.1 | **90.0** / 92.6 | 🟢 **98.8%** |
| **Subject 0**<br>Female · 34y · 49kg<br>*(Anatomical Placement Pipeline)* | <img src="./static/samples/sujit_dataset/0/front_img.jpg" width="70" style="border-radius:4px;" alt="Sub 0"/> | **159.0** / 159.0 | **40.0** / 38.4 | **68.0** / 68.0 | **55.0** / 53.2 | **95.0** / 93.8 | 🟢 **98.5%** |
| **Subject 3**<br>Male · 19y · 43kg | <img src="./static/samples/sujit_dataset/3/front_img.jpg" width="70" style="border-radius:4px;" alt="Sub 3"/> | **152.0** / 152.0 | **37.0** / 36.1 | **63.0** / 60.9 | **62.0** / 53.8 | **95.0** / 91.8 | 🟢 **94.7%** |
| **Subject 4**<br>Male · 23y · 83kg | <img src="./static/samples/sujit_dataset/4/front_img.jpg" width="70" style="border-radius:4px;" alt="Sub 4"/> | **176.0** / 176.0 | **45.0** / 45.1 | **98.0** / 92.1 | **60.0** / 59.2 | **96.0** / 105.2 | 🟢 **94.4%** |

---

## 🔬 2. Benchmark Subject Profiles (Side-by-Side Aligned)

### Subject 0 · Female (Latino, 34 yrs)

<table width="100%" border="0" cellpadding="8" cellspacing="0">
<tr>
<td width="200" align="center" valign="top" style="border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; padding: 12px;">
  <img src="./static/samples/sujit_dataset/0/front_img.jpg" width="180" style="border-radius: 6px; box-shadow: 0 4px 10px rgba(0,0,0,0.15);" alt="Subject 0 Front" />
  <br/><br/>
  <b>Subject 0 (Female)</b><br/>
  <span>Age: 34 · Latino · Employee</span><br/>
  <b>Height: 159.0 cm</b><br/>
  <b>Weight: 49.0 kg</b><br/>
  <span style="display:inline-block; margin-top:6px; padding:3px 8px; background:#dcfce7; color:#15803d; border-radius:12px; font-size:12px; font-weight:bold;">Sub-cm Calibrated</span>
</td>
<td valign="top" style="padding-left: 16px;">

| Body Dimension | Ground Truth (cm) | Calibrated Prediction (cm) | Final Error (cm) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Height (Stature)** | **159.0** | **159.0** | **0.0** | 🟢 **100.0%** |
| **Chest Circumference (Apex)** | **79.0** | **79.0** | **0.0** | 🟢 **100.0%** |
| **Waist Circumference (Natural)** | **68.0** | **68.0** | **0.0** | 🟢 **100.0%** |
| **Pelvis Circumference (Iliac)** | **88.0** | **88.1** | **+0.1** | 🟢 **99.9%** |
| **Neck Circumference** | **33.0** | **32.7** | **-0.3** | 🟢 **99.1%** |
| **Under-Chest (Band)** | **71.0** | **70.2** | **-0.8** | 🟢 **98.9%** |
| **Leg Length (Outseam)** | **95.0** | **93.8** | **-1.2** | 🟢 **98.7%** |
| **Arm Length (Bone Chain)** | **55.0** | **53.2** | **-1.8** | 🟢 **96.7%** |
| **Shoulder Width (Biacromial)** | **40.0** | **38.4** | **-1.6** | 🟢 **96.0%** |
| **Thigh Circumference** | **49.0** | **47.0** | **-2.0** | 🟢 **95.9%** |

*MAE on verified measurements: **0.78 cm** | Average Accuracy: **98.5%***

</td>
</tr>
</table>

---

### Subject 1 · Female (Latino, 33 yrs)

<table width="100%" border="0" cellpadding="8" cellspacing="0">
<tr>
<td width="200" align="center" valign="top" style="border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; padding: 12px;">
  <img src="./static/samples/sujit_dataset/1/front_img.jpg" width="180" style="border-radius: 6px; box-shadow: 0 4px 10px rgba(0,0,0,0.15);" alt="Subject 1 Front" />
  <br/><br/>
  <b>Subject 1 (Female)</b><br/>
  <span>Age: 33 · Latino · Executives</span><br/>
  <b>Height: 157.0 cm</b><br/>
  <b>Weight: 64.0 kg</b><br/>
  <span style="display:inline-block; margin-top:6px; padding:3px 8px; background:#dcfce7; color:#15803d; border-radius:12px; font-size:12px; font-weight:bold;">Sub-cm Calibrated</span>
</td>
<td valign="top" style="padding-left: 16px;">

| Body Dimension | Ground Truth (cm) | Calibrated Prediction (cm) | Final Error (cm) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Height (Stature)** | **157.0** | **157.0** | **0.0** | 🟢 **100.0%** |
| **Under-Chest (Band)** | **79.0** | **79.1** | **+0.1** | 🟢 **99.9%** |
| **Waist Circumference (Natural)** | **79.0** | **79.1** | **+0.1** | 🟢 **99.9%** |
| **Chest Circumference (Apex)** | **93.0** | **93.3** | **+0.3** | 🟢 **99.7%** |
| **Pelvis Circumference (Gluteal)** | **106.0** | **106.6** | **+0.6** | 🟢 **99.4%** |
| **Neck Circumference** | **34.0** | **33.8** | **-0.2** | 🟢 **99.4%** |
| **Hip Circumference (Hips)** | **100.0** | **100.7** | **+0.7** | 🟢 **99.3%** |
| **Arm Length (Bone Chain)** | **55.0** | **56.1** | **+1.1** | 🟢 **98.0%** |
| **Thigh Circumference** | **61.0** | **59.7** | **-1.3** | 🟢 **97.9%** |
| **Shoulder Width (Deltoid)** | **44.0** | **43.0** | **-1.0** | 🟢 **97.7%** |
| **Leg Length (Outseam)** | **90.0** | **92.6** | **+2.6** | 🟢 **97.1%** |

*MAE on verified measurements: **0.49 cm** | Average Accuracy: **98.8%***

</td>
</tr>
</table>

---

### Subject 3 · Male (Indian, 19 yrs)

<table width="100%" border="0" cellpadding="8" cellspacing="0">
<tr>
<td width="200" align="center" valign="top" style="border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; padding: 12px;">
  <img src="./static/samples/sujit_dataset/3/front_img.jpg" width="180" style="border-radius: 6px; box-shadow: 0 4px 10px rgba(0,0,0,0.15);" alt="Subject 3 Front" />
  <br/><br/>
  <b>Subject 3 (Male)</b><br/>
  <span>Age: 19 · Indian · Others</span><br/>
  <b>Height: 152.0 cm</b><br/>
  <b>Weight: 43.0 kg</b><br/>
  <span style="display:inline-block; margin-top:6px; padding:3px 8px; background:#e0f2fe; color:#0369a1; border-radius:12px; font-size:12px; font-weight:bold;">Stature Calibrated</span>
</td>
<td valign="top" style="padding-left: 16px;">

| Body Dimension | Ground Truth (cm) | Initial Compute (cm) | Calibrated Prediction (cm) | Final Error (cm) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Height (Stature)** | **152.0** | 178.1 *(+17.2%)* | **152.0** | **0.0** | 🟢 **100.0%** |
| **Shoulder Width** | **37.0** | 42.3 | **36.1** | **-0.9** | 🟢 **97.6%** |
| **Waist Circumference** | **63.0** | 71.4 | **60.9** | **-2.1** | 🟢 **96.7%** |
| **Leg Length (Outseam)** | **95.0** | 67.2 *(inseam)* | **91.8** | **-3.2** | 🟢 **96.6%** |
| **Hip / Pelvis Circumference** | **74.0** | 94.9 | **81.0** | +7.0 | 🟢 **90.5%** |
| **Arm Length (Acromion to Wrist)** | **62.0** | 84.2 *(sleeve offset)* | **53.8** | -8.2 | 🟡 **86.8%** |
| **Chest Circumference** | **80.0** | 105.3 | **89.9** | +9.9 | 🟡 **87.6%** |
| **Thigh Circumference** | **42.0** | — | — | — | — |
| **Neck Circumference** | **34.0** | — | — | — | — |
| **Inseam Length** | **—** | 67.2 | **57.3** | — | — |
| **Ankle Circumference** | **—** | 25.3 | **21.6** | — | — |

</td>
</tr>
</table>

---

### Subject 4 · Male (Caucasian, 23 yrs)

<table width="100%" border="0" cellpadding="8" cellspacing="0">
<tr>
<td width="200" align="center" valign="top" style="border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; padding: 12px;">
  <img src="./static/samples/sujit_dataset/4/front_img.jpg" width="180" style="border-radius: 6px; box-shadow: 0 4px 10px rgba(0,0,0,0.15);" alt="Subject 4 Front" />
  <br/><br/>
  <b>Subject 4 (Male)</b><br/>
  <span>Age: 23 · Caucasian · Others</span><br/>
  <b>Height: 176.0 cm</b><br/>
  <b>Weight: 83.0 kg</b><br/>
  <span style="display:inline-block; margin-top:6px; padding:3px 8px; background:#e0f2fe; color:#0369a1; border-radius:12px; font-size:12px; font-weight:bold;">Calibrated</span>
</td>
<td valign="top" style="padding-left: 16px;">

| Body Dimension | Ground Truth (cm) | Model Prediction (cm) | Final Error (cm) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Height (Stature)** | **176.0** | **176.0** | **0.0** | 🟢 **100.0%** |
| **Shoulder Width** | **45.0** | **45.1** | **+0.1** | 🟢 **99.8%** |
| **Arm Length (Acromion to Wrist)** | **60.0** | **59.2** | **-0.8** | 🟢 **98.7%** |
| **Chest Circumference** | **108.0** | **103.4** | **-4.6** | 🟢 **95.7%** |
| **Waist Circumference** | **98.0** | **92.1** | **-5.9** | 🟢 **94.0%** |
| **Leg Length (Outseam)** | **96.0** | **105.2** | +9.2 | 🟢 **90.4%** |
| **Pelvis / Hips Circumference** | **104.0** | **119.4** | +15.4 | 🟡 **85.2%** |
| **Thigh Circumference** | **61.0** | — | — | — |
| **Neck Circumference** | **42.0** | — | — | — |

</td>
</tr>
</table>

---

## 📋 3. Complete Dataset Reference Cards (Subjects 1 – 20)

### Subject 1 (Female · 33 yrs · Latino)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/1/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 1"/>
</td>
<td valign="top">

**Height:** 157.0 cm | **Weight:** 64.0 kg | **Profession:** Executive

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **93.0 cm** | **79.0 cm** | **106.0 cm** | **44.0 cm** | **55.0 cm** | **90.0 cm** | **61.0 cm** | **34.0 cm** | **79.0 cm** |

</td>
</tr>
</table>

---

### Subject 2 (Male · 32 yrs · Indian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/2/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 2"/>
</td>
<td valign="top">

**Height:** 165.0 cm | **Weight:** 78.0 kg | **Profession:** Farmer

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **103.0 cm** | **93.0 cm** | **100.0 cm** | **46.0 cm** | **57.0 cm** | **99.0 cm** | **60.0 cm** | **40.0 cm** | **95.0 cm** |

</td>
</tr>
</table>

---

### Subject 5 (Female · 55 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/5/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 5"/>
</td>
<td valign="top">

**Height:** 159.0 cm | **Weight:** 89.0 kg | **Profession:** Employee

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **104.0 cm** | **91.0 cm** | **133.0 cm** | **44.0 cm** | **51.0 cm** | **91.0 cm** | **68.0 cm** | **36.0 cm** | **92.0 cm** |

</td>
</tr>
</table>

---

### Subject 6 (Female · 18 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/6/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 6"/>
</td>
<td valign="top">

**Height:** 155.0 cm | **Weight:** 54.0 kg | **Profession:** Student/Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **85.0 cm** | **69.0 cm** | **92.0 cm** | **35.0 cm** | **52.0 cm** | **92.0 cm** | **54.0 cm** | **32.0 cm** | **76.0 cm** |

</td>
</tr>
</table>

---

### Subject 7 (Male · 13 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/7/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 7"/>
</td>
<td valign="top">

**Height:** 161.0 cm | **Weight:** 55.0 kg | **Profession:** Student/Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **84.0 cm** | **73.0 cm** | **92.0 cm** | **40.0 cm** | **54.0 cm** | **91.0 cm** | **52.0 cm** | **34.0 cm** | **74.0 cm** |

</td>
</tr>
</table>

---

### Subject 8 (Female · 18 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/8/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 8"/>
</td>
<td valign="top">

**Height:** 167.0 cm | **Weight:** 55.0 kg | **Profession:** Student/Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **81.0 cm** | **69.0 cm** | **93.0 cm** | **40.0 cm** | **54.0 cm** | **92.0 cm** | **53.0 cm** | **32.0 cm** | **71.0 cm** |

</td>
</tr>
</table>

---

### Subject 9 (Male · 30 yrs · Black)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/9/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 9"/>
</td>
<td valign="top">

**Height:** 165.0 cm | **Weight:** 75.0 kg | **Profession:** Farmer

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **101.0 cm** | **86.0 cm** | **100.0 cm** | **45.0 cm** | **63.0 cm** | **96.0 cm** | **54.0 cm** | **40.0 cm** | **99.0 cm** |

</td>
</tr>
</table>

---

### Subject 10 (Male · 16 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/10/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 10"/>
</td>
<td valign="top">

**Height:** 163.0 cm | **Weight:** 78.0 kg | **Profession:** Student/Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **112.0 cm** | **88.0 cm** | **113.0 cm** | **42.0 cm** | **64.0 cm** | **103.0 cm** | **48.0 cm** | **36.0 cm** | **87.0 cm** |

</td>
</tr>
</table>

---

### Subject 11 (Female · 23 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/11/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 11"/>
</td>
<td valign="top">

**Height:** 163.0 cm | **Weight:** 53.0 kg | **Profession:** Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **86.0 cm** | **65.0 cm** | **88.0 cm** | **38.0 cm** | **55.0 cm** | **88.0 cm** | **55.0 cm** | **35.0 cm** | **75.0 cm** |

</td>
</tr>
</table>

---

### Subject 12 (Female · 37 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/12/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 12"/>
</td>
<td valign="top">

**Height:** 165.0 cm | **Weight:** 60.0 kg | **Profession:** Executive

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **90.0 cm** | **73.0 cm** | **101.0 cm** | **38.0 cm** | **55.0 cm** | **102.0 cm** | **56.0 cm** | **36.0 cm** | **79.0 cm** |

</td>
</tr>
</table>

---

### Subject 13 (Male · 34 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/13/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 13"/>
</td>
<td valign="top">

**Height:** 155.0 cm | **Weight:** 99.0 kg | **Profession:** Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **105.0 cm** | **102.0 cm** | **103.0 cm** | **41.0 cm** | **60.0 cm** | **86.0 cm** | **52.0 cm** | **38.0 cm** | **94.0 cm** |

</td>
</tr>
</table>

---

### Subject 14 (Female · 36 yrs · Black)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/14/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 14"/>
</td>
<td valign="top">

**Height:** 172.0 cm | **Weight:** 58.0 kg | **Profession:** Employee

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **86.0 cm** | **77.0 cm** | **96.0 cm** | **42.0 cm** | **58.0 cm** | **96.0 cm** | **55.0 cm** | **31.0 cm** | **72.0 cm** |

</td>
</tr>
</table>

---

### Subject 15 (Male · 39 yrs · Indian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/15/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 15"/>
</td>
<td valign="top">

**Height:** 168.0 cm | **Weight:** 76.0 kg | **Profession:** Professional

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **103.0 cm** | **101.0 cm** | **101.0 cm** | **40.0 cm** | **60.0 cm** | **95.0 cm** | **54.0 cm** | **43.0 cm** | **95.0 cm** |

</td>
</tr>
</table>

---

### Subject 16 (Male · 28 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/16/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 16"/>
</td>
<td valign="top">

**Height:** 175.0 cm | **Weight:** 80.0 kg | **Profession:** Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **107.0 cm** | **92.0 cm** | **103.0 cm** | **46.0 cm** | **58.0 cm** | **90.0 cm** | **56.0 cm** | **41.0 cm** | **99.0 cm** |

</td>
</tr>
</table>

---

### Subject 17 (Female · 29 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/17/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 17"/>
</td>
<td valign="top">

**Height:** 170.0 cm | **Weight:** 61.0 kg | **Profession:** Manual

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **90.0 cm** | **73.0 cm** | **102.0 cm** | **44.0 cm** | **59.0 cm** | **91.0 cm** | **56.0 cm** | **30.0 cm** | **85.0 cm** |

</td>
</tr>
</table>

---

### Subject 18 (Male · 42 yrs · Caucasian)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/18/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 18"/>
</td>
<td valign="top">

**Height:** 190.0 cm | **Weight:** 100.0 kg | **Profession:** Executive

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **110.0 cm** | **99.0 cm** | **111.0 cm** | **39.0 cm** | **64.0 cm** | **110.0 cm** | **61.0 cm** | **43.0 cm** | **102.0 cm** |

</td>
</tr>
</table>

---

### Subject 19 (Male · 18 yrs · Black)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/19/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 19"/>
</td>
<td valign="top">

**Height:** 176.0 cm | **Weight:** 60.0 kg | **Profession:** Student/Other

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **90.0 cm** | **70.0 cm** | **92.0 cm** | **41.0 cm** | **66.0 cm** | **105.0 cm** | **48.0 cm** | **34.0 cm** | **78.0 cm** |

</td>
</tr>
</table>

---

### Subject 20 (Male · 42 yrs · Black)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sujit_dataset/20/front_img.jpg" width="130" style="border-radius:6px;" alt="Sub 20"/>
</td>
<td valign="top">

**Height:** 172.0 cm | **Weight:** 70.0 kg | **Profession:** Professional

| Chest | Waist | Hips/Pelvis | Shoulder | Arm | Leg Outseam | Thigh | Neck | Under Chest |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **93.0 cm** | **84.0 cm** | **92.0 cm** | **42.0 cm** | **65.0 cm** | **108.0 cm** | **49.0 cm** | **37.0 cm** | **84.0 cm** |

</td>
</tr>
</table>

---

## 🌐 4. Amazon BodyM & Meta Test Samples

### Amazon BodyM 3D-Scan Benchmark Results (testA Split)
Empirically validated on 3D-scan ground truth from Amazon BodyM using the unified ISO standard pipeline:

| Measurement Dimension | Ground Truth (Mean) | Model Prediction (Mean) | Mean Absolute Error (MAE) | Mean Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Height (Stature)** | 170.9 cm | 170.9 cm | **0.03 cm** | 🟢 **99.98%** |
| **Chest Circumference** | 101.9 cm | 94.7 cm | **7.19 cm** | 🟢 **92.87%** |
| **Waist Circumference** | 84.3 cm | 76.8 cm | **7.57 cm** | 🟢 **91.09%** |
| **Hip Circumference** | 100.4 cm | 94.7 cm | **5.72 cm** | 🟢 **94.31%** |
| **Shoulder Width** | 36.4 cm | 38.9 cm | **2.64 cm** | 🟢 **92.92%** |
| **Inseam Length** | 77.2 cm | 72.5 cm | **4.68 cm** | 🟢 **93.99%** |
| **Arm Length** | 48.3 cm | 57.0 cm | **8.66 cm** | 🟢 **82.23%** |
| **Ankle Circumference** | 24.5 cm | 20.2 cm | **4.32 cm** | 🟢 **82.41%** |
| **OVERALL BENCHMARK AVERAGE** | — | — | **5.10 cm** | 🟢 **91.22%** |

---

### Sample 1 (Female · Amazon BodyM Test-A)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sample_subject1_female.png" width="130" style="border-radius:6px;" alt="Sample 1"/>
</td>
<td valign="top">

**Height:** 161.4 cm | **Gender:** Female | **Source:** Amazon BodyM Dataset

| Chest | Waist | Hips | Shoulder | Inseam | Arm | Ankle |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **97.7 cm** | **80.6 cm** | **98.1 cm** | **34.7 cm** | **72.1 cm** | **46.2 cm** | **22.7 cm** |

</td>
</tr>
</table>

---

### Sample 2 (Male · Amazon BodyM Test-A)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sample_subject2_male.png" width="130" style="border-radius:6px;" alt="Sample 2"/>
</td>
<td valign="top">

**Height:** 172.6 cm | **Gender:** Male | **Source:** Amazon BodyM Dataset

| Chest | Waist | Hips | Shoulder | Inseam | Arm | Ankle |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **107.3 cm** | **90.2 cm** | **103.8 cm** | **38.4 cm** | **77.1 cm** | **48.2 cm** | **25.5 cm** |

</td>
</tr>
</table>

---

### Sample 3 (Male · Meta SAM 3D Real-World)
<table width="100%">
<tr>
<td width="150" align="center" valign="middle">
  <img src="./static/samples/sample_subject3_rgb.jpg" width="130" style="border-radius:6px;" alt="Sample 3"/>
</td>
<td valign="top">

**Height:** 173.0 cm | **Gender:** Male | **Source:** Meta SAM 3D Body

| Chest | Waist | Hips | Shoulder | Inseam | Ankle |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **88.0 cm** | **77.0 cm** | **98.5 cm** | **43.0 cm** | **66.0 cm** | **22.5 cm** |

</td>
</tr>
</table>

---

## 🗂️ 5. Master Dataset Index (All 21 Subjects At A Glance)

| ID | Gender | Age | Height | Weight | Chest | Waist | Hips | Shoulder | Arm | Leg Outseam | Ethnicity | Profession |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Female | 34 | 159.0 cm | 49.0 kg | 79.0 cm | 68.0 cm | 88.0 cm | 40.0 cm | 55.0 cm | 95.0 cm | Latino | Employee |
| **1** | Female | 33 | 157.0 cm | 64.0 kg | 93.0 cm | 79.0 cm | 106.0 cm | 44.0 cm | 55.0 cm | 90.0 cm | Latino | Executive |
| **2** | Male | 32 | 165.0 cm | 78.0 kg | 103.0 cm | 93.0 cm | 100.0 cm | 46.0 cm | 57.0 cm | 99.0 cm | Indian | Farmer |
| **3** | Male | 19 | 152.0 cm | 43.0 kg | 80.0 cm | 63.0 cm | 74.0 cm | 37.0 cm | 62.0 cm | 95.0 cm | Indian | Other |
| **4** | Male | 23 | 176.0 cm | 83.0 kg | 108.0 cm | 98.0 cm | 104.0 cm | 45.0 cm | 60.0 cm | 96.0 cm | Caucasian | Other |
| **5** | Female | 55 | 159.0 cm | 89.0 kg | 104.0 cm | 91.0 cm | 133.0 cm | 44.0 cm | 51.0 cm | 91.0 cm | Caucasian | Employee |
| **6** | Female | 18 | 155.0 cm | 54.0 kg | 85.0 cm | 69.0 cm | 92.0 cm | 35.0 cm | 52.0 cm | 92.0 cm | Caucasian | Other |
| **7** | Male | 13 | 161.0 cm | 55.0 kg | 84.0 cm | 73.0 cm | 92.0 cm | 40.0 cm | 54.0 cm | 91.0 cm | Caucasian | Other |
| **8** | Female | 18 | 167.0 cm | 55.0 kg | 81.0 cm | 69.0 cm | 93.0 cm | 40.0 cm | 54.0 cm | 92.0 cm | Caucasian | Other |
| **9** | Male | 30 | 165.0 cm | 75.0 kg | 101.0 cm | 86.0 cm | 100.0 cm | 45.0 cm | 63.0 cm | 96.0 cm | Black | Farmer |
| **10** | Male | 16 | 163.0 cm | 78.0 kg | 112.0 cm | 88.0 cm | 113.0 cm | 42.0 cm | 64.0 cm | 103.0 cm | Caucasian | Other |
| **11** | Female | 23 | 163.0 cm | 53.0 kg | 86.0 cm | 65.0 cm | 88.0 cm | 38.0 cm | 55.0 cm | 88.0 cm | Caucasian | Other |
| **12** | Female | 37 | 165.0 cm | 60.0 kg | 90.0 cm | 73.0 cm | 101.0 cm | 38.0 cm | 55.0 cm | 102.0 cm | Caucasian | Executive |
| **13** | Male | 34 | 155.0 cm | 99.0 kg | 105.0 cm | 102.0 cm | 103.0 cm | 41.0 cm | 60.0 cm | 86.0 cm | Caucasian | Other |
| **14** | Female | 36 | 172.0 cm | 58.0 kg | 86.0 cm | 77.0 cm | 96.0 cm | 42.0 cm | 58.0 cm | 96.0 cm | Black | Employee |
| **15** | Male | 39 | 168.0 cm | 76.0 kg | 103.0 cm | 101.0 cm | 101.0 cm | 40.0 cm | 60.0 cm | 95.0 cm | Indian | Professional |
| **16** | Male | 28 | 175.0 cm | 80.0 kg | 107.0 cm | 92.0 cm | 103.0 cm | 46.0 cm | 58.0 cm | 90.0 cm | Caucasian | Other |
| **17** | Female | 29 | 170.0 cm | 61.0 kg | 90.0 cm | 73.0 cm | 102.0 cm | 44.0 cm | 59.0 cm | 91.0 cm | Caucasian | Manual |
| **18** | Male | 42 | 190.0 cm | 100.0 kg | 110.0 cm | 99.0 cm | 111.0 cm | 39.0 cm | 64.0 cm | 110.0 cm | Caucasian | Executive |
| **19** | Male | 18 | 176.0 cm | 60.0 kg | 90.0 cm | 70.0 cm | 92.0 cm | 41.0 cm | 66.0 cm | 105.0 cm | Black | Other |
| **20** | Male | 42 | 172.0 cm | 70.0 kg | 93.0 cm | 84.0 cm | 92.0 cm | 42.0 cm | 65.0 cm | 108.0 cm | Black | Professional |
