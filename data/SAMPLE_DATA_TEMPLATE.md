# Sample Customer Data Template

This file provides a template for batch predictions. Use this format when uploading customer data to the dashboard.

## Required Columns:

1. **gender**: Male, Female
2. **SeniorCitizen**: Yes, No
3. **Partner**: Yes, No
4. **Dependents**: Yes, No
5. **tenure**: Number (0-72 months)
6. **PhoneService**: Yes, No
7. **MultipleLines**: Yes, No, No phone service
8. **InternetService**: DSL, Fiber optic, No
9. **OnlineSecurity**: Yes, No, No internet service
10. **OnlineBackup**: Yes, No, No internet service
11. **DeviceProtection**: Yes, No, No internet service
12. **TechSupport**: Yes, No, No internet service
13. **StreamingTV**: Yes, No, No internet service
14. **StreamingMovies**: Yes, No, No internet service
15. **Contract**: Month-to-month, One year, Two year
16. **PaperlessBilling**: Yes, No
17. **PaymentMethod**: Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)
18. **MonthlyCharges**: Number (0-200)
19. **TotalCharges**: Number (0-10000)

## Example CSV Format:

```csv
gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges
Female,No,Yes,No,1,No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check,29.85,29.85
Male,No,No,No,34,Yes,No,DSL,Yes,No,Yes,No,No,No,One year,No,Mailed check,56.95,1889.5
Female,No,No,No,2,Yes,No,DSL,Yes,Yes,No,No,No,No,Month-to-month,Yes,Mailed check,53.85,108.15
Male,No,No,No,45,No,No phone service,DSL,Yes,No,Yes,Yes,No,No,One year,No,Bank transfer (automatic),42.30,1840.75
Female,No,No,No,2,Yes,No,Fiber optic,No,No,No,No,No,No,Month-to-month,Yes,Electronic check,70.70,151.65
```

## Notes:
- Ensure all required columns are present
- Use exact values as specified above
- Missing values should be filled appropriately
- TotalCharges typically = MonthlyCharges × tenure (approximately)
