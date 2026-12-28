"""Generate the fictional Northstar Robotics .txt corpus in data/sample_docs/.

All documents are invented for this local demo. They deliberately share codes with
the Parquet/DuckDB DWH (WP-HOME-2025, WP-IND-2024, EB-07, B2025-14, OVERHEAT)
so the hybrid router can enrich RAG queries with DWH facts, while holding narrative
policy and engineering details that do not exist in the structured tables.
"""

from __future__ import annotations

from pathlib import Path

from rag.config import ROOT

DOCS: dict[str, str] = {
    "warranty_policy_wp_home_2025.txt": """Northstar Robotics — Consumer Warranty Policy WP-HOME-2025
Effective 1 January 2025. Applies to XR-4, XR-4-Pro, VB-2, DX-100, CH-30,
SENSOR-K2, FILTER-F5, and GRIP-G1.

Coverage: 24 months from the original purchase date on parts and labor for defects
in materials and workmanship. The battery pack is covered for 18 months. Accessories
carry a 12-month limit.

Registration requirement: owners must register their product within 30 days of the
order date to keep full coverage. Registration submitted after day 30 converts the
claim to out-of-warranty billing unless a published recall bulletin says otherwise.
Orders in the orders table with warranty_registered_at within 30 days of order_date
count as eligible registrations.

Exclusions: accidental damage, liquid immersion, unauthorized disassembly, use of
third-party chargers, and cosmetic wear. Normal consumable wear on filters and
brushes is not a defect.

Transferability: coverage transfers to a second owner if the original registration
record is updated and the unit passes a remote diagnostic check.

Remedies: repair, replacement with a refurbished unit, or refund of the net purchase
price at Northstar's discretion. See the recall bulletin EB-07 for specific thermal
remedies on affected XR-4 units.
""",
    "warranty_policy_wp_ind_2024.txt": """Northstar Robotics — Industrial Warranty Policy WP-IND-2024
Effective 1 July 2024. Applies to ARM-6, ARM-9, ARM-12, and CAL-KIT.

Coverage: 36 months from original invoice date on parts, labor, and on-site field
service. Motion controllers and harmonic drives are covered for 24 months.

On-site response: enterprise customers receive a 48-hour on-site response target
in EMEA and North America, and 72 hours in APAC and LATAM, subject to the service
level agreement. Preventive calibration is included at months 12 and 24.

Registration: industrial units must be commissioned by an authorized integrator,
and the commissioning record serves as the warranty registration timestamp. Units
commissioned more than 30 days after delivery require a manual inspection before
coverage is activated.

Exclusions: operation outside the rated duty cycle, unauthorized payload
modifications, missing safety interlocks, and operation above the ambient
temperature ceiling stated in the product specification.

Claims are logged with a failure code such as MOTOR_ERR, SENSOR_CAL, or OVERHEAT
and tracked in the warranty claims ledger.
""",
    "recall_bulletin_eb_07.txt": """Northstar Robotics — Safety Recall Bulletin EB-07
Issued 12 December 2025. Status: active. Affected product: Northstar XR-4 Home Robot.

Affected population: XR-4 units shipped from manufacturing batch B2025-14 during
September through November 2025. A supplier change to the thermal interface pad
reduced heat transfer around the compute module, producing OVERHEAT failures under
sustained navigation loads.

Remedy: Northstar will replace the thermal interface pad and update the thermal
control firmware free of charge. The replacement uses the original specified pad
material and restores the 7.4 N·m mounting torque on the compute heatsink.

Warranty extension: for affected XR-4 units in batch B2025-14, the standard
24-month consumer term is extended from 14 → 20 months on the compute and motor
drive assemblies, beginning at the date of the remedy service. Owners do not need
to prove timely registration to receive the EB-07 remedy.

Customer guidance: stop using the unit if the chassis becomes unusually warm or
emits the three-tone thermal warning, then contact support with the serial number
and batch code. Replacement turnaround is targeted at 10 business days.
""",
    "field_service_report_overheat.txt": """Northstar Robotics — Field Service Analysis: OVERHEAT Failure Mode
Prepared by Reliability Engineering, Q1 2026.

The OVERHEAT failure code is raised when the compute module temperature exceeds
92 degrees Celsius for more than 180 seconds or when the thermal throttling loop
fails to recover. Analysis of returned XR-4 units shows two distinct mechanisms.

Mechanism A is confined to batch B2025-14 and recall bulletin EB-07: a lower
conductivity thermal pad causes elevated junction temperatures after roughly
400 operating hours. Mean repair cost for this mechanism is higher because the
compute heatsink must be removed and re-torqued.

Mechanism B is age-related dust accumulation on the intake filter across the wider
fleet. In the legacy pre-2025 pilot fleet, the median time to first thermal event
was 26 months, which informed the 24-month consumer coverage window of
WP-HOME-2025.

Recommended diagnostics: confirm the batch code, inspect the filter, verify fan
speed telemetry, and re-check heatsink mounting torque before replacing the
compute board. Technicians should record the failure code and resolution days in
the claims ledger so the warranty claim rate can be monitored by product and month.
""",
    "batch_b2025_14_traceability.txt": """Northstar Robotics — Manufacturing Batch Traceability: B2025-14
Batch code B2025-14 is assigned to XR-4 units assembled at the Austin line between
1 September 2025 and 30 November 2025.

The batch used thermal interface pad lot PAD-2508-A from a newly qualified
supplier. Incoming inspection passed the lot against the legacy conductivity
specification, but the lot behaved differently under sustained thermal cycling.
Lot PAD-2508-A was quarantined on 5 December 2025 and is no longer in production.

Serial numbers for B2025-14 fall in the range XR4-25-090001 through XR4-25-114800,
though not every serial in that span belongs to the affected batch. Always confirm
the batch_code column on the order record before applying recall bulletin EB-07.

The replacement program tracks repair costs per claim and reports units shipped
from the batch against OVERHEAT claims in the monthly reliability review.
""",
    "product_xr4_spec.txt": """Northstar Robotics — Product Specification: XR-4 Home Robot
Model code XR-4, category home_robot, launched 15 January 2025, list price 899 USD.

Dimensions 34 x 34 x 48 cm, mass 11.2 kg. Navigation uses a 2D lidar, three
depth cameras, and an inertial suite. The compute module uses a fan-cooled heatsink
mounted at 7.4 N·m of torque.

Battery runtime is 150 minutes in standard cleaning mode and 95 minutes in heavy
navigation mode. Charging dock DX-100 or CH-30 is included in the retail box.

Operating range: 10 to 35 degrees Celsius ambient, 20 to 80 percent relative
humidity. Maintain at least 15 cm of clearance on all sides during operation.

Standard warranty policy is WP-HOME-2025. Recall bulletin EB-07 applies only to
units from batch B2025-14. Consumables include FILTER-F5 and SENSOR-K2 parts.
""",
    "product_arm9_spec.txt": """Northstar Robotics — Product Specification: ARM-9 Industrial Arm
Model code ARM-9, category industrial_arm, launched 1 June 2024, list price 4200 USD.

Six-axis articulated arm with 9 kg payload, 1.35 m reach, and repeatability of
plus or minus 0.05 mm. Harmonic drive gearboxes are lubricated for 20,000 hours
at rated duty. Integrated force torque sensing supports compliant assembly tasks.

Controller requires a 24 V DC supply and an Ethernet fieldbus connection. Safe
operation requires the safety interlock loop to be closed during motion.

Covered by industrial warranty WP-IND-2024 with 36-month parts and labor,
48-hour on-site response in EMEA and North America, and scheduled calibration at
months 12 and 24. Common failure codes are MOTOR_ERR and SENSOR_CAL.
""",
    "installation_guide_xr4.txt": """Northstar Robotics — XR-4 Installation and Commissioning Guide

Unpack the robot, dock, and power adapter. Place the dock against a wall with
clear space to the left and right, then connect the dock to a grounded outlet.

Before first launch, inspect the compute heatsink fasteners. The factory torque
specification is 7.4 N·m; a loose fastener can appear as an OVERHEAT failure
under load. Do not exceed 8.0 N·m, which may strip the aluminum insert.

Register the unit in the Northstar owner portal within 30 days of the order date.
Enter the batch code printed on the underside label; units from batch B2025-14
display an EB-07 service notice automatically.

Run the 20-minute baseline mapping cycle and confirm that the dust filter is
seated. Keep the intake clear of rugs and curtains.
""",
    "registration_campaign_2025.txt": """Northstar Robotics — Warranty Registration Campaign, Autumn 2025

During the autumn 2025 launch push, a share of XR-4 buyers registered their units
more than 30 days after the order date. Under WP-HOME-2025 those orders are not
counted as eligible registration orders and carry standard proof-of-purchase
requirements at claim time.

The campaign team compared eligible registration orders against later OVERHEAT
claims to estimate the effect of late registration on service cost. The analysis
found that late-registered units had similar failure rates but longer resolution
times because support had to verify purchase records manually.

Recall bulletin EB-07 overrides the registration deadline for affected batch
B2025-14 units, so owners of those units receive the remedy regardless of when
they registered.
""",
    "emea_enterprise_seasonal_program.txt": """Northstar Robotics — EMEA Enterprise Seasonal Procurement Program

In November and December 2025, Northstar ran a capital-budget procurement program
for enterprise customers in EMEA. The program bundled ARM-6, ARM-9, ARM-12, and
CAL-KIT orders with extended on-site commissioning and prioritized spare parts.

This program explains the November-December 2025 concentration of industrial arm
revenue in the EMEA enterprise segment. Orders were primarily placed through the
direct and distributor channels, in quantities of four to eight units per order.

Because the orders are standard completed sales, they are included in revenue,
units_sold, and gross_margin_pct in the sales marts. The on-site commissioning
cost is booked separately and does not reduce product net_revenue.
""",
    "failure_codes_reference.txt": """Northstar Robotics — Warranty Failure Code Reference

OVERHEAT: compute or motor drive temperature exceeded the safe threshold. For
XR-4 batch B2025-14, cross-check recall bulletin EB-07 before authorizing repair.

BAT_DEGRADE: battery capacity below 80 percent of rated capacity within the
battery coverage window of WP-HOME-2025.

SENSOR_CAL: lidar, depth camera, or force sensor failed calibration tolerance;
common on ARM-9 after heavy duty cycles.

MOTOR_ERR: joint motor overcurrent, encoder fault, or harmonic drive binding;
common on industrial arms under WP-IND-2024.

CONNECTIVITY: wireless or fieldbus dropouts caused by interference or a faulty
module; lowest average repair cost of the five codes.

Every claim in the warranty claims fact table carries one of these codes plus a
repair_cost and resolution_days value.
""",
    "service_level_agreement.txt": """Northstar Robotics — Customer Service Level Agreement

Severity 1 safety issues, including active thermal recalls such as EB-07, receive
a same-day response and a free replacement path. Northstar notifies affected
owners using the registration contact on file.

Severity 2 functional failures receive next-business-day triage and a target
resolution of 7 calendar days. Severity 3 cosmetic or advisory issues receive a
response within 3 business days.

Enterprise accounts under WP-IND-2024 receive a 48-hour on-site response target
in EMEA and North America. Resolution days are measured from claim_date to the
date the repaired or replacement unit is returned to service.
""",
    "quality_audit_q3_2025.txt": """Northstar Robotics — Supplier Quality Audit, Q3 2025

The Austin assembly line qualified a second-source vendor for the thermal
interface pad used in XR-4 compute modules. Lot PAD-2508-A passed incoming
visual and thickness checks but exhibited lower thermal conductivity under
sustained load.

The audit recommended a 90-day enhanced monitoring window for XR-4 production.
That monitoring flagged the elevated OVERHEAT claim rate for batch B2025-14 in
November 2025, leading to recall bulletin EB-07 on 12 December 2025.

Corrective actions: reinstate the original pad specification, add a thermal
cycling lot test, and record pad lot identifiers against batch codes.
""",
    "customer_support_playbook.txt": """Northstar Robotics — Support Agent Playbook

Step 1: collect the product_id, order_id, batch_code, and claim failure code.
Step 2: check whether the order falls under WP-HOME-2025 or WP-IND-2024 and
whether warranty_registered_at is within 30 days of order_date.
Step 3: if the product is XR-4 and batch_code is B2025-14, apply recall
bulletin EB-07 immediately; do not bill the customer or require registration.
Step 4: for OVERHEAT on other batches, send the filter inspection and heatsink
torque checklist before dispatching a technician.
Step 5: log the repair_cost and resolution_days when the case closes.
""",
    "returns_and_refunds_policy.txt": """Northstar Robotics — Order Status and Returns Policy

Orders in the sales ledger are marked completed, returned, or cancelled. Revenue
and units_sold count completed orders only; returned and cancelled orders are
excluded from net_revenue.

A buyer has 30 days from delivery to request a return of an unopened unit.
Opened units with an EB-07 safety notice are handled as a recall remedy rather
than a standard return, and shipping is prepaid by Northstar.

Refunds use the net_revenue amount recorded on the original order, including any
discount applied at checkout.
""",
    "region_channel_operations.txt": """Northstar Robotics — Regional and Channel Operations

Northstar sells through three channels: online, distributor, and direct.
Customers are grouped into four regions: North America, EMEA, APAC, and LATAM,
and into three segments: consumer, smb, and enterprise.

Online orders dominate consumer volume, while distributor and direct channels
carry most industrial arm volume. Enterprise accounts are usually served direct
with region-specific on-site service terms described in the service level
agreement.

Regional operations teams review claim_count and warranty_claim_rate by region
and month, and compare the share of eligible registration orders across channels.
""",
}


def build_corpus(out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or (ROOT / "data" / "sample_docs")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, text in DOCS.items():
        p = out_dir / name
        p.write_text(text.strip() + "\n", encoding="utf-8")
        written.append(p)
    (out_dir / "README.md").write_text(
        "# Sample corpus\n\n"
        "Text-only RAG fixtures for the fictional Northstar Robotics domain. "
        "Only `.txt` files are ingested; this README is intentionally ignored "
        "to demonstrate the loader's extension check (`rag ingest --strict`).\n",
        encoding="utf-8",
    )
    return written


if __name__ == "__main__":
    files = build_corpus()
    print(f"Wrote {len(files)} .txt documents to {ROOT / 'data' / 'sample_docs'}")
