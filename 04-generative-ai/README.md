# Stage 5 — Generative AI

## 5.3 — APIs and Python Integration

### Overview

This section explores how to integrate Large Language Models (LLMs) into Python applications using the OpenAI API.

The exercises cover API configuration, authentication, prompt construction, structured outputs, function calling, error handling and practical applications in industrial engineering.

### Project structure

```text
04-generative-ai/
├── API-Connection/
│   ├── test_connection.py
│   ├── first_api_call.py
│   ├── classify_incident.py
│   ├── classify_incident_json.py
│   ├── function_calling.py
│   ├── technical_report.txt
│   └── technical_report_extractor.py
└── APIs/
    └── .env  (local only, excluded from Git)
```

### Exercises

| File | Description |
|---|---|
| `test_connection.py` | Tests API authentication and connectivity. |
| `first_api_call.py` | Makes the first API request from Python. |
| `classify_incident.py` | Classifies industrial incidents using an LLM. |
| `classify_incident_json.py` | Implements structured JSON outputs for incident classification. |
| `function_calling.py` | Demonstrates how an LLM can request the execution of Python functions. |
| `technical_report.txt` | Simulated industrial inspection report used as input. |
| `technical_report_extractor.py` | Extracts and validates structured information from a technical report. |

### Technical report extraction project

**Objective:** Build a Python application that extracts relevant information from an industrial inspection report using an LLM.

The application:

1. Reads a technical report from a `.txt` file.
2. Sends the report to the OpenAI API.
3. Uses Structured Outputs and JSON Schema to define the expected response.
4. Converts the JSON response into a Python dictionary.
5. Validates dates, numerical values, lists and Boolean fields.
6. Saves the extracted information as a JSON file.

**Example application:** Extracting operational data and maintenance recommendations from a wind turbine generator temperature incident.

### Technologies

- Python
- OpenAI Python SDK
- OpenAI Responses API
- Structured Outputs
- JSON and JSON Schema
- python-dotenv
- Git and GitHub

### Setup

Install the required dependencies:

```bash
pip install openai python-dotenv
```

Create a `.env` file inside the `APIs` folder:

```text
OPENAI_API_KEY=your_api_key_here
```

Never upload this file or expose API credentials in source code.

### Execution

Run any exercise from the `API-Connection` directory:

```bash
python test_connection.py
```

For the technical report extraction project:

```bash
python technical_report_extractor.py
```

The program generates `extracted_data.json` containing the extracted and validated information. This generated file is excluded from Git.

### Key learning outcomes

- Understanding API requests and responses.
- Managing API keys and environment variables.
- Integrating LLMs into Python applications.
- Implementing Structured Outputs and JSON Schema.
- Validating and processing model-generated data.
- Understanding Function Calling and tool integration.
- Building a practical AI application for industrial engineering.

### Limitations

The technical report used in this project is fictional. The application demonstrates the extraction workflow but has not been validated against real industrial inspection reports.