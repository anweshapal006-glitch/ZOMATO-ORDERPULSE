<!-- MOCK POLICY FOR DEVELOPMENT ONLY — NOT AN OFFICIAL ZOMATO POLICY -->
# Mock Gold, Fraud & Escalation Policy (Development Only)

## GOLD-1.4 Gold on-time guarantee
For Zomato Gold members, the delay compensation cap in CX-REF-2.3 is raised to ₹250 per order. Credits are issued to the Zomato wallet only.
max_credit_inr: 250

## FRAUD-3.1 Repeat claims
Customers with more than 4 compensation claims in a rolling 30-day window must be reviewed by a human support agent before any credit is issued.
max_credit_inr: 0

## ESC-4.1 High-value order escalation
Any order with order_value_inr above ₹2,500 or requested credit above ₹500 must be escalated to a human support agent.
max_credit_inr: 0
