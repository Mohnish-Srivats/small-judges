# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Hardcoded tool definitions for tau-sq telecom domain in OpenAI function calling schema format.
"""

TELECOM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_customer_by_phone",
            "description": "Retrieve customer information using their phone number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "phone_number": {
                        "type": "string",
                        "description": "The phone number of the customer to retrieve."
                    }
                },
                "required": ["phone_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_by_id",
            "description": "Retrieve customer information using their customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The unique customer ID."
                    }
                },
                "required": ["customer_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_by_name",
            "description": "Retrieve customer information using their full name and date of birth.",
            "parameters": {
                "type": "object",
                "properties": {
                    "full_name": {
                        "type": "string",
                        "description": "The full name of the customer."
                    },
                    "dob": {
                        "type": "string",
                        "description": "The date of birth of the customer in YYYY-MM-DD format."
                    }
                },
                "required": ["full_name", "dob"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_details_by_id",
            "description": "Get detailed information for a specific ID (line ID or bill ID).",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "The ID to retrieve details for (line ID or bill ID)."
                    }
                },
                "required": ["id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "suspend_line",
            "description": "Suspend a customer's phone line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to suspend."
                    },
                    "reason": {
                        "type": "string",
                        "description": "The reason for suspending the line."
                    }
                },
                "required": ["customer_id", "line_id", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "resume_line",
            "description": "Resume a suspended phone line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to resume."
                    }
                },
                "required": ["customer_id", "line_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_bills_for_customer",
            "description": "Retrieve billing history for a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of bills to retrieve (default: 12).",
                        "default": 12
                    }
                },
                "required": ["customer_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_payment_request",
            "description": "Send a payment request to the customer for a specific bill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "bill_id": {
                        "type": "string",
                        "description": "The bill ID to request payment for."
                    }
                },
                "required": ["customer_id", "bill_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_data_usage",
            "description": "Get data usage information for a specific line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to check data usage for."
                    }
                },
                "required": ["customer_id", "line_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "enable_roaming",
            "description": "Enable international roaming for a phone line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to enable roaming for."
                    }
                },
                "required": ["customer_id", "line_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "disable_roaming",
            "description": "Disable international roaming for a phone line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to disable roaming for."
                    }
                },
                "required": ["customer_id", "line_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human_agents",
            "description": "Transfer the customer to a human agent with a summary of their issue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "A summary of the customer's issue to provide to the human agent."
                    }
                },
                "required": ["summary"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "refuel_data",
            "description": "Add additional data to a customer's line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer ID."
                    },
                    "line_id": {
                        "type": "string",
                        "description": "The line ID to add data to."
                    },
                    "gb_amount": {
                        "type": "number",
                        "description": "The amount of data to add in gigabytes."
                    }
                },
                "required": ["customer_id", "line_id", "gb_amount"]
            }
        }
    }
]
