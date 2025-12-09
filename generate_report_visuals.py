"""
Generate visualizations for conference report
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

# Load data
df = pd.read_csv('detections.csv')

# Create output directory for figures
Path('report_figures').mkdir(exist_ok=True)

# 1. Detection Distribution Over Time (Frames)
plt.figure(figsize=(10, 4))
frame_counts = df.groupby('frame').size()
plt.bar(frame_counts.index, frame_counts.values, color='steelblue', alpha=0.7)
plt.xlabel('Frame Number', fontsize=12)
plt.ylabel('Number of Detections', fontsize=12)
plt.title('License Plate Detections Over Video Timeline', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('report_figures/detection_timeline.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created detection timeline plot")

# 2. Vehicle Type Distribution
plt.figure(figsize=(8, 5))
vehicle_counts = df['vehicle_class'].value_counts()
colors = ['#3498db', '#e74c3c', '#2ecc71']
plt.pie(vehicle_counts.values, labels=vehicle_counts.index, autopct='%1.1f%%', 
        startangle=90, colors=colors, textprops={'fontsize': 11})
plt.title('Distribution of Detected Vehicle Types', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('report_figures/vehicle_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created vehicle distribution plot")

# 3. Detection Confidence Distribution
plt.figure(figsize=(10, 5))
plt.hist(df['confidence'], bins=20, color='mediumseagreen', alpha=0.7, edgecolor='black')
plt.axvline(df['confidence'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["confidence"].mean():.3f}')
plt.xlabel('Confidence Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Detection Confidence Score Distribution', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('report_figures/confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created confidence distribution plot")

# 4. OCR Success vs Failure
plt.figure(figsize=(8, 5))
ocr_success = df['plate_text'].apply(lambda x: 'Recognized' if x not in ['UNKNOWN', 'ERROR'] else 'Failed')
ocr_counts = ocr_success.value_counts()
bars = plt.bar(ocr_counts.index, ocr_counts.values, color=['#27ae60', '#e67e22'], alpha=0.8, edgecolor='black')
plt.ylabel('Number of Detections', fontsize=12)
plt.title('OCR Recognition Success Rate', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}\n({height/len(df)*100:.1f}%)',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('report_figures/ocr_success_rate.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created OCR success rate plot")

# 5. Bounding Box Size Distribution
df['bbox_width'] = df['x2'] - df['x1']
df['bbox_height'] = df['y2'] - df['y1']
df['bbox_area'] = df['bbox_width'] * df['bbox_height']

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(df['bbox_width'], df['bbox_height'], alpha=0.6, c=df['confidence'], 
                cmap='viridis', s=50, edgecolors='black', linewidth=0.5)
axes[0].set_xlabel('Width (pixels)', fontsize=11)
axes[0].set_ylabel('Height (pixels)', fontsize=11)
axes[0].set_title('Bounding Box Dimensions', fontsize=12, fontweight='bold')
axes[0].grid(alpha=0.3)

axes[1].hist(df['bbox_area'], bins=15, color='coral', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Bounding Box Area (pixels²)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('Bounding Box Area Distribution', fontsize=12, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('report_figures/bbox_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created bounding box analysis plot")

# 6. Detection Statistics Table (as image)
fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('tight')
ax.axis('off')

stats_data = [
    ['Metric', 'Value'],
    ['Total Detections', str(len(df))],
    ['Unique Frames', str(df['frame'].nunique())],
    ['Total Frames Processed', '377'],
    ['Detection Rate', f'{df["frame"].nunique()/377*100:.1f}%'],
    ['OCR Success Rate', f'{len(df[~df["plate_text"].isin(["UNKNOWN", "ERROR"])])/len(df)*100:.1f}%'],
    ['Mean Confidence', f'{df["confidence"].mean():.3f}'],
    ['Cars Detected', str(len(df[df["vehicle_class"] == "car"]))],
    ['Buses Detected', str(len(df[df["vehicle_class"] == "bus"]))],
    ['Trucks Detected', str(len(df[df["vehicle_class"] == "truck"]))],
]

table = ax.table(cellText=stats_data, cellLoc='left', loc='center',
                colWidths=[0.6, 0.4])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

# Style header row
for i in range(2):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(stats_data)):
    for j in range(2):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#ecf0f1')
        else:
            table[(i, j)].set_facecolor('white')

plt.title('Detection Statistics Summary', fontsize=14, fontweight='bold', pad=20)
plt.savefig('report_figures/statistics_table.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Created statistics table")

# 7. System Architecture Diagram Data
print("\n✅ All visualizations generated successfully!")
print("\nGenerated files:")
import os
for file in os.listdir('report_figures'):
    print(f"  - report_figures/{file}")
