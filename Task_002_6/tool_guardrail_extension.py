TOOL_PERMISSIONS = {
    "supervisor": {"load_sales_data", "calculate_kpis"},
    "data_loader": {"load_sales_data"},
    "sales_analyst": {"calculate_kpis"},
    "anomaly_detector": {"detect_sales_anomalies"},
    "report_reviewer": {"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"},
}

def tool_guardrail(agent: str, tool: str) -> bool:
    return tool in TOOL_PERMISSIONS.get(agent, set())

assert tool_guardrail("supervisor", "export_dashboard") == False
assert tool_guardrail("report_reviewer", "export_dashboard") == True