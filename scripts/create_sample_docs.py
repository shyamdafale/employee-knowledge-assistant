"""Generate the sample company documents in data/documents/.

Nimbus Technologies is a FICTIONAL company; all policies below are invented
for demonstration. The generated files are committed to the repo, so you only
need this script if you want to change or regenerate them.

    pip install -r requirements-dev.txt
    python scripts/create_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "documents"

# --------------------------------------------------------------------------- content
LEAVE_POLICY = {
    "title": "Nimbus Technologies - Leave Policy (Version 3.2, effective 1 April 2026)",
    "sections": [
        ("1. Purpose and scope", [
            "This policy explains the types of leave available to employees of Nimbus Technologies and how to apply for them. "
            "It applies to all full-time and part-time employees. Interns and contractors are covered by their own agreements.",
            "The leave year runs from 1 April to 31 March.",
        ]),
        ("2. Annual leave (earned leave)", [
            "Full-time employees receive 24 working days of paid annual leave per leave year. Annual leave accrues at 2 days per completed month of service.",
            "Part-time employees receive annual leave on a pro-rata basis according to their contracted hours.",
            "Employees who join part-way through the leave year receive a pro-rata entitlement from their joining date.",
            "Annual leave must be requested in the HR portal (NimbusHR) at least 7 calendar days in advance for absences of 3 days or more. "
            "Shorter absences should be requested at least 1 working day in advance. Requests are approved by the reporting manager.",
        ]),
        ("3. Carry-forward and encashment", [
            "Up to 10 days of unused annual leave may be carried forward into the next leave year. Any balance above 10 days lapses on 31 March.",
            "Carried-forward leave must be used by 30 September of the new leave year; any carried-forward days not used by then lapse.",
            "Leave encashment is allowed only at the time of resignation or retirement, for a maximum of 30 days of accumulated annual leave, "
            "paid at the basic salary rate.",
        ]),
        ("4. Sick leave", [
            "Employees receive 12 days of paid sick leave per leave year. Sick leave cannot be carried forward and cannot be encashed.",
            "For sick leave of more than 2 consecutive days, a medical certificate from a registered medical practitioner must be uploaded to NimbusHR within 3 days of returning to work.",
        ]),
        ("5. Casual leave", [
            "Employees receive 6 days of casual leave per leave year for personal matters. Casual leave cannot be combined with annual leave and may not exceed 3 consecutive days.",
        ]),
        ("6. Parental leave", [
            "Maternity leave: 26 weeks of fully paid leave for the first two children, and 12 weeks for the third child onwards. Up to 8 weeks may be taken before the expected delivery date.",
            "Paternity leave: 10 working days of paid leave, to be taken within 3 months of the child's birth or adoption.",
            "Adoption leave: 12 weeks of paid leave for the primary caregiver adopting a child below 3 months of age.",
        ]),
        ("7. Other leave", [
            "Bereavement leave: 5 days of paid leave on the death of an immediate family member (spouse, child, parent, sibling or parent-in-law).",
            "Marriage leave: 3 days of paid leave, once during employment.",
            "Public holidays: the company observes 12 public holidays per calendar year. The list is published in NimbusHR every December.",
            "Leave without pay may be granted for up to 3 months with approval from the department head and HR.",
        ]),
        ("8. Contact", [
            "Questions about this policy should be sent to hr@nimbus-tech.example.",
        ]),
    ],
}

TRAVEL_POLICY = {
    "title": "Nimbus Technologies - Business Travel and Expense Policy (Version 2.0)",
    "sections": [
        ("1. Approval and booking", [
            "All business travel must be approved in advance by the reporting manager through the Travel module in NimbusHR.",
            "Domestic flights must be booked at least 14 days in advance and international flights at least 21 days in advance, unless the trip is urgent and approved by the department head.",
            "All flights, trains and hotels must be booked through the company travel desk (travel@nimbus-tech.example). Personal bookings are reimbursed only with written approval.",
        ]),
        ("2. Class of travel", [
            "Flights shorter than 6 hours: economy class for all employees.",
            "Flights of 6 hours or longer: premium economy for all employees; business class for Directors and above.",
            "Train travel: AC 2-tier for all employees.",
        ]),
        ("3. Hotel limits (per night, including taxes)", [
            "Tier 1 cities (Mumbai, Delhi NCR, Bengaluru): up to INR 9,000 per night.",
            "Tier 2 cities (Pune, Hyderabad, Chennai, Kolkata, Ahmedabad): up to INR 6,500 per night.",
            "Other domestic locations: up to INR 4,500 per night.",
            "International: up to USD 220 per night, or the limit published for that city by the travel desk.",
        ]),
        ("4. Daily allowance (per diem)", [
            "Domestic travel: INR 1,500 per day for meals and local incidentals. No receipts are required for the per diem.",
            "International travel: USD 60 per day.",
            "If meals are provided by a client or at a conference, the per diem is reduced by 50% for that day.",
        ]),
        ("5. Local transport", [
            "Airport and local transfers by app-based cab are reimbursed at actual cost with receipts. Use of a personal car is reimbursed at INR 12 per km.",
        ]),
        ("6. Expense claims", [
            "Expense claims must be submitted in NimbusHR within 15 days of returning from the trip, with itemised receipts for every expense above INR 500.",
            "Approved claims are paid with the next monthly salary.",
            "Alcohol, personal entertainment, laundry for trips shorter than 5 days, and traffic fines are not reimbursable.",
        ]),
        ("7. Travel insurance and safety", [
            "All employees on international travel are covered by the company's travel insurance. The policy number and emergency helpline are shared by the travel desk with the booking.",
        ]),
    ],
}

CODE_OF_CONDUCT = {
    "title": "Nimbus Technologies - Code of Conduct",
    "sections": [
        ("1. Our values", [
            "We act with integrity, treat everyone with respect, protect customer data, and speak up when something is wrong.",
        ]),
        ("2. Respectful workplace", [
            "Nimbus Technologies has zero tolerance for harassment, discrimination or bullying of any kind, whether in the office, at off-site events or online.",
            "Complaints of sexual harassment are handled by the Internal Committee (IC), which can be contacted at ic@nimbus-tech.example.",
        ]),
        ("3. Gifts and hospitality", [
            "Employees may accept gifts from vendors, customers or partners only if the value is below INR 2,000 and the gift is not cash or a cash equivalent (such as gift cards or vouchers).",
            "Any gift above INR 2,000 must be declined politely, or declared to the Compliance team within 5 working days using the Gift Declaration form in NimbusHR.",
            "Employees must never offer or accept gifts or hospitality during an active tender or contract negotiation.",
        ]),
        ("4. Conflicts of interest", [
            "Employees must disclose any situation where personal interests could conflict with the company's interests, including outside employment, board positions, or relatives working for a vendor.",
            "Outside employment or freelance work requires prior written approval from HR.",
        ]),
        ("5. Confidential information", [
            "Customer data, source code, pricing and unreleased product plans are confidential. They must not be shared outside the company or uploaded to public AI tools or personal storage.",
        ]),
        ("6. Social media", [
            "Only the Corporate Communications team may speak on behalf of the company. Employees should state that views on personal social media accounts are their own.",
        ]),
        ("7. Reporting concerns (whistleblowing)", [
            "Concerns can be reported to your manager, HR, or anonymously through the Ethics Hotline at ethics@nimbus-tech.example. Retaliation against anyone who reports a concern in good faith is prohibited.",
            "Violations of this Code may lead to disciplinary action, up to and including termination of employment.",
        ]),
    ],
}

HANDBOOK = {
    "title": "Nimbus Technologies Employee Handbook",
    "sections": [
        ("Welcome", [
            "Welcome to Nimbus Technologies, a cloud software company headquartered in Pune with offices in Bengaluru and Hyderabad. "
            "This handbook gives an overview of how we work. Detailed rules are in the individual policies (Leave Policy, Travel Policy, Benefits Guide, IT Security Policy and Code of Conduct).",
        ]),
        ("Working hours and hybrid work", [
            "Standard working hours are 40 hours per week, Monday to Friday. Core collaboration hours are 11:00 to 16:00 IST, when employees are expected to be available.",
            "Nimbus follows a hybrid model: employees work from the office at least 2 days per week (Tuesday and Thursday are team days). Fully remote arrangements require approval from the department head and HR.",
            "Employees working from home receive a one-time home office setup allowance of INR 15,000 and an internet reimbursement of INR 1,000 per month.",
        ]),
        ("Probation and confirmation", [
            "New employees have a probation period of 6 months. During probation the notice period is 15 days. Confirmation is communicated in writing by HR after a review with the manager.",
        ]),
        ("Notice period and resignation", [
            "After confirmation, the notice period is 60 days for all employees, and 90 days for Directors and above. Resignations are submitted in NimbusHR.",
            "Unused annual leave cannot be used to shorten the notice period unless the manager agrees in writing.",
        ]),
        ("Payroll", [
            "Salaries are paid on the last working day of each month. Payslips and tax documents are available in NimbusHR.",
        ]),
        ("Performance reviews", [
            "Performance reviews take place twice a year, in April and October. Salary revisions are effective from 1 July each year.",
        ]),
        ("Learning and development", [
            "Each employee has an annual learning budget of INR 40,000 for courses, certifications and conferences, approved by the manager. Certification exam fees are reimbursed in full on passing.",
        ]),
        ("Employee referral programme", [
            "Employees who refer a candidate who is hired receive a referral bonus of INR 50,000 (INR 75,000 for senior roles), paid after the new hire completes 3 months of service.",
        ]),
        ("Dress code", [
            "Smart casual is the norm. Business formal attire is expected when meeting customers.",
        ]),
    ],
}

BENEFITS = {
    "title": "Nimbus Technologies Benefits Guide 2026",
    "intro": "This guide summarises the benefits available to full-time employees from their first day of employment.",
    "table": [
        ("Benefit", "Coverage", "Notes"),
        ("Group health insurance", "INR 5,00,000 per family per year", "Covers employee, spouse, up to 2 children; parents can be added at employee cost"),
        ("Top-up health cover", "Additional INR 10,00,000", "Optional, premium deducted from salary"),
        ("Term life insurance", "3 times annual fixed pay", "Company paid"),
        ("Accident insurance", "INR 25,00,000", "Company paid, worldwide 24x7"),
        ("Annual health check-up", "1 per year", "For employee and spouse, at partner clinics"),
        ("Meal card", "INR 2,200 per month", "Tax-efficient meal vouchers"),
        ("Gym / wellness", "INR 1,500 per month", "Reimbursed against receipts"),
    ],
    "sections": [
        ("Health insurance claims", [
            "Cashless treatment is available at network hospitals by showing the Nimbus health card. For planned hospitalisation, inform the insurer at least 48 hours in advance.",
            "Reimbursement claims must be submitted within 30 days of discharge through the insurer's portal.",
        ]),
        ("Retirement benefits", [
            "Provident Fund: the company contributes 12% of basic salary to the employee's Provident Fund account.",
            "Gratuity is paid as per the Payment of Gratuity Act after 5 years of continuous service.",
        ]),
        ("Employee Assistance Programme (EAP)", [
            "Free and confidential counselling for employees and their families is available 24x7 through the EAP helpline. Up to 6 counselling sessions per year are free.",
        ]),
        ("Enrolment", [
            "New joiners must enrol dependants within 30 days of joining. Changes outside this window are allowed only after a life event such as marriage or the birth of a child, within 30 days of the event.",
        ]),
    ],
}

IT_POLICY_MD = """# Nimbus Technologies - IT and Information Security Policy

## 1. Accounts and passwords
- Passwords must be at least 14 characters long and must not reuse any of your last 5 passwords.
- Passwords expire every 180 days. You will be reminded 10 days before expiry.
- Multi-factor authentication (MFA) using the Nimbus Authenticator app is mandatory for email, VPN and all business applications.
- Never share your password or MFA codes with anyone, including IT staff.

## 2. VPN access
- The VPN (Nimbus SecureConnect) is required to access internal systems from outside the office.
- **To reset your VPN password:** go to the self-service portal at https://passwordreset.nimbus-tech.example, sign in with your employee ID, verify with MFA, and choose a new password. The VPN uses your network (single sign-on) password, so the new password also applies to email.
- If you are locked out after 5 failed attempts, the account unlocks automatically after 30 minutes, or you can raise a ticket with the IT Service Desk.

## 3. Laptops and devices
- Every employee receives a company laptop. Laptops are refreshed every 3 years.
- Lost or stolen devices must be reported to the IT Service Desk and your manager within 24 hours.
- Personal devices may access email only through the approved mobile management app.
- Installing unapproved software is not allowed. Request software through the IT self-service catalogue.

## 4. Data protection
- Customer data must be stored only in approved company systems. Copying customer data to USB drives is blocked.
- Confidential documents must not be uploaded to public AI tools. Use the approved internal AI assistant instead.
- Report suspected phishing emails using the "Report Phish" button in Outlook.

## 5. IT Service Desk
- Portal: https://itsupport.nimbus-tech.example
- Phone: extension 4357 (HELP), available 24x7.
- Priority 1 (business-critical) incidents receive a response within 30 minutes; standard requests within 1 business day.
"""

FAQ_TXT = """Nimbus Technologies - Frequently Asked Questions

Q: Where can I see my leave balance?
A: Your leave balance is shown on the Leave dashboard in NimbusHR. Balances are updated daily.

Q: Who do I contact for payroll questions?
A: Email payroll@nimbus-tech.example. Payroll queries are answered within 2 business days.

Q: How do I get an employment verification letter?
A: Request it from the Letters section in NimbusHR. Letters are issued within 3 business days.

Q: Is there a shuttle service to the Pune office?
A: Yes. Company shuttles run from Hinjewadi Phase 1 and Kharadi every 30 minutes between 8:00 and 10:30, and between 17:00 and 20:00.

Q: Can I work from another city for a few weeks?
A: Temporary work from another city in India for up to 4 weeks per year is allowed with manager approval. Working from outside India requires approval from HR and Legal because of tax and visa rules.

Q: When are the office cafeterias open?
A: Cafeterias are open from 8:00 to 20:00 on working days.

Q: How do I book a meeting room?
A: Meeting rooms are booked through the Rooms tab in Outlook.

Q: What is the office address in Pune?
A: Nimbus Technologies, Tower B, 5th Floor, Fictional Tech Park, Hinjewadi Phase 1, Pune 411057.
"""


# --------------------------------------------------------------------------- writers
def write_pdf(path: Path, content: dict) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(content["title"], styles["Title"]), Spacer(1, 12)]
    for i, (heading, paragraphs) in enumerate(content["sections"]):
        if i and i % 4 == 0:
            story.append(PageBreak())  # make multi-page PDFs so page citations are visible
        story.append(Paragraph(heading, styles["Heading2"]))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 6))
    SimpleDocTemplate(str(path), pagesize=A4, title=content["title"]).build(story)


def write_docx(path: Path, content: dict) -> None:
    doc = DocxDocument()
    doc.add_heading(content["title"], level=0)
    if content.get("intro"):
        doc.add_paragraph(content["intro"])
    if content.get("table"):
        rows = content["table"]
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = "Light Grid Accent 1"
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    for heading, paragraphs in content["sections"]:
        doc.add_heading(heading, level=1)
        for text in paragraphs:
            doc.add_paragraph(text)
    doc.save(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_pdf(OUT / "Leave_Policy.pdf", LEAVE_POLICY)
    write_pdf(OUT / "Travel_Policy.pdf", TRAVEL_POLICY)
    write_pdf(OUT / "Code_of_Conduct.pdf", CODE_OF_CONDUCT)
    write_docx(OUT / "Employee_Handbook.docx", HANDBOOK)
    write_docx(OUT / "Benefits_Guide.docx", BENEFITS)
    (OUT / "IT_Security_Policy.md").write_text(IT_POLICY_MD, encoding="utf-8")
    (OUT / "Company_FAQ.txt").write_text(FAQ_TXT, encoding="utf-8")
    print(f"Sample documents written to {OUT}")


if __name__ == "__main__":
    main()
