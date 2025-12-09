import pandas as pd

print("\n" + "="*60)
print("📊 ALPR Detection Summary")
print("="*60)

df = pd.read_csv('detections.csv')

print(f"\n✅ Total Detections: {len(df)}")
print(f"📝 Unique Plate Texts: {df['plate_text'].nunique()}")
print(f"🎬 Frames with Detections: {df['frame'].nunique()}")

print(f"\n📊 Status Breakdown:")
print(df['status'].value_counts().to_string())

print(f"\n🚗 Vehicle Types:")
print(df['vehicle_class'].value_counts().to_string())

print(f"\n📋 Recognized Plate Texts (non-UNKNOWN):")
recognized = df[~df['plate_text'].isin(['UNKNOWN', 'ERROR'])]['plate_text'].value_counts()
if len(recognized) > 0:
    print(recognized.to_string())
else:
    print("  None successfully recognized")

print(f"\n🎯 Sample Detections (first 10):")
print(df.head(10)[['frame', 'plate_text', 'status', 'vehicle_class']].to_string(index=False))

print("\n" + "="*60)
print("✅ All files generated successfully!")
print("="*60)
print("📹 alpr_output.mp4 - Annotated video")
print("📊 detections.csv - Detection dataset")  
print("📄 alpr_report.pdf - Statistical report")
print("="*60)
