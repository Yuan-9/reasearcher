# Reasearcher Project

This project is a web application for scientific research knowledge graph construction. It consists of a Python FastAPI backend and a Vue.js frontend.

## Environment Setup

### Backend

1.  **Navigate to the backend directory:**
    ```bash
    cd backend
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required Python packages:**
    ```bash
    pip install -r requirements.txt
    ```

### Frontend

1.  **Navigate to the frontend directory:**
    ```bash
    cd frontend
    ```

2.  **Install the required Node.js packages:**
    ```bash
    npm install
    ```

## Running the Application

### Backend

1.  **Navigate to the `backend` directory.**
2.  **Start the FastAPI server:**
    ```bash
    uvicorn api.main:app --reload --port 8000
    ```
    The backend will be running at `http://127.0.0.1:8000`.

### Frontend

1.  **Navigate to the `frontend` directory.**
2.  **Start the Vite development server:**
    ```bash
    npm run dev
    ```
    The frontend will be accessible in your browser, usually at `http://localhost:5173`.

