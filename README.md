# 🌿 AuraDerm — AI Skincare Diagnosis & Product Recommendation Backend

Welcome to the backend repository for **AuraDerm**, an AI-powered skincare recommendation platform. 

This backend combines:
1. **PyTorch Deep Learning Classifier (`EfficientNetV2-M`)**: Analyzes skin photos across 22 conditions.
2. **Google Gemini LLM (`gemini-3-flash-preview`)**: Handles conversational chat and autonomous tool calling.
3. **Deterministic Safety Guard**: Hard-coded safety check that escalates high-risk skin conditions to dermatologists.
4. **Supabase Product Catalog Integration**: Fetches real-time skincare products matching identified skin conditions.
5. **System Design Rate Limiter**: Protects API endpoints against spam with sliding-window rate limiting.

---

## 📐 Architecture & Workflow

```text
[ Website (React/Next.js) ] / [ Android/iOS App ]
                      │
                      ▼  POST /api/v1/chat
        ┌─────────────────────────────┐
        │   FastAPI Backend Server    │
        └──────────────┬──────────────┘
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
    ┌─────────────────┐ ┌──────────────────┐
    │ PyTorch Model   │ │  Google Gemini   │
    │ (EfficientNet)  │ │ (Tool Calling)   │
    └────────┬────────┘ └────────┬─────────┘
             │                   │
             └─────────┬─────────┘
                       ▼
           ┌──────────────────────┐
           │  Supabase Database   │
           │  (Products Catalog)  │
           └──────────────────────┘
```

---

## ⚙️ Quick Start & Local Server Setup

### 1. Prerequisites & Installation

```bash
# Clone repository
git clone <your-repo-url>
cd aura_dataset

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` and fill in your Gemini API key:

```env
# 1. Gemini AI API Key (Get from https://aistudio.google.com/)
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-3-flash-preview

# 2. PyTorch Model Settings
MODEL_PATH=best_model.pth
CONFIDENCE_THRESHOLD=0.6

# Optional Hugging Face Auto-Download (If best_model.pth is not present locally)
HF_MODEL_REPO=Prabhath1403/auraderm-efficientnetv2
HF_MODEL_FILENAME=best_model.pth

# 3. Rate Limiting Settings
RATE_LIMIT_REQUESTS_PER_MINUTE=15
RATE_LIMIT_WINDOW_SECONDS=60

# 4. Optional Supabase Integration (Leave blank to use internal mock catalog)
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-supabase-anon-key
SUPABASE_TABLE=products

# 5. FastAPI Server Config
HOST=0.0.0.0
PORT=8000
```

### 3. Start Local Server

```bash
source venv/bin/activate
python3 main.py
```
- **Server URL**: `http://localhost:8000`
- **Interactive Swagger Docs**: `http://localhost:8000/docs`

### 4. Interactive Terminal Chatbot Testing

You can test the full AI pipeline directly in your terminal:
```bash
python3 test_chatbot_terminal.py
```
*Terminal Commands:*
- `Enter image path`: Prompt at startup for any test image file.
- `/load <path>`: Load and analyze a new image file on the fly.
- `/image`: Re-display classification confidence probabilities.
- `/reset`: Clear conversation history.
- `/quit`: Exit terminal session.

---

## 🛢️ Supabase Integration Guide (Database Setup)

Products recommended by the AI chatbot can be stored in and fetched from your **Supabase Database**.

### Step 1: Create the SQL Table in Supabase

Open your **Supabase Dashboard → SQL Editor** and execute:

```sql
-- Create products table
create table if not exists public.products (
    id text primary key,
    name text not null,
    description text,
    price numeric(10, 2),
    suitable_for_conditions text[] not null default '{}',
    image_url text default ''
);

-- Insert sample skincare catalog items
insert into public.products (id, name, description, price, suitable_for_conditions, image_url) values
('prod_001', 'Gentle Acne Cleanser', 'Salicylic acid 2% face wash for mild to moderate acne.', 14.99, array['acne', 'blackheads', 'pores'], 'https://example.com/acne-cleanser.jpg'),
('prod_002', 'Rosacea Relief Cream', 'Azelaic acid 10% cream to calm redness and inflammation.', 22.50, array['rosacea', 'redness'], 'https://example.com/rosacea-cream.jpg'),
('prod_003', 'Eczema Repair Balm', 'Colloidal oatmeal intensive moisturiser for dry, irritated skin.', 18.00, array['eczema', 'dry skin'], 'https://example.com/eczema-balm.jpg'),
('prod_004', 'Dark Spot Correcting Serum', 'Vitamin C 15% + Niacinamide serum for hyperpigmentation.', 29.99, array['dark spots', 'hyperpigmentation'], 'https://example.com/dark-spot-serum.jpg'),
('prod_005', 'Antifungal Skin Cream', 'Clotrimazole 1% cream for fungal skin infections.', 11.99, array['fungal infections', 'tinea', 'ringworm'], 'https://example.com/antifungal.jpg');
```

### Step 2: Enable Supabase in `.env`

Add your project credentials to `.env`:
```env
SUPABASE_URL=https://xxxxxxxxx.supabase.co
SUPABASE_KEY=eyJhbGciOiJIUzI1NiIsIn...
SUPABASE_TABLE=products
```
*Note: If Supabase credentials are missing or unconfigured, the backend automatically uses its local fallback catalog without crashing.*

---

## 📱 Developer Integration Guide (Website & Mobile App)

This section contains everything required for **Frontend (React/Next.js/Vue)** and **Mobile (Android/Flutter/iOS)** developers to integrate the AuraDerm API.

### Endpoint Overview

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Main unified chat & AI analysis endpoint |
| `POST` | `/api/v1/upload-image` | Optional separate image upload endpoint |
| `GET` | `/api/v1/health` | Health check endpoint |

---

### 1. Unified Chat API: `POST /api/v1/chat`

This single endpoint powers all chat interactions, supporting text messages, base64 images, or uploaded image IDs.

#### Request Headers
```http
Content-Type: application/json
```

#### Request Payload Schema
```json
{
  "user_id": "string (Required: Unique user or session ID)",
  "message": "string (Optional if image provided)",
  "image": "string (Optional: Base64-encoded image string OR image_id)"
}
```

#### Request Payload Examples

**Example A: Text-Only Question**
```json
{
  "user_id": "user_session_987",
  "message": "What product helps with redness on my cheeks?"
}
```

**Example B: Message + Base64 Image**
```json
{
  "user_id": "user_session_987",
  "message": "I noticed these bumps on my forehead. What are they?",
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD..."
}
```

**Example C: Message + Previously Uploaded `image_id`**
```json
{
  "user_id": "user_session_987",
  "message": "Can you analyze this image for me?",
  "image": "a1b2c3d4-e5f6-7890-abcd-1234567890ab"
}
```

---

#### Response Schemas

**Success Response (`200 OK`)**
```json
{
  "reply": "Based on the image analysis, this pattern looks consistent with mild acne (99.8% confidence). I recommend starting with a gentle cleanser containing Salicylic Acid. Here are suitable products from our catalog:\n\n1. **Gentle Acne Cleanser** ($14.99) - Salicylic acid 2% face wash."
}
```

**Rate Limit Exceeded Response (`429 Too Many Requests`)**
```json
{
  "error": "Rate limit exceeded",
  "detail": "Too many requests. Please try again in 15 seconds.",
  "retry_after_seconds": 15
}
```
*Response Headers:* `Retry-After: 15`

---

#### Code Integration Examples

##### JavaScript / TypeScript (Web / Node.js)
```javascript
async function sendChatMessage(userId, message, base64Image = null) {
  const payload = {
    user_id: userId,
    message: message,
  };

  if (base64Image) {
    payload.image = base64Image;
  }

  const response = await fetch("http://localhost:8000/api/v1/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (response.status === 429) {
    const errorData = await response.json();
    alert(`Slow down! ${errorData.detail}`);
    return;
  }

  const data = await response.json();
  console.log("AuraDerm Reply:", data.reply);
  return data.reply;
}
```

##### Dart / Flutter (Mobile)
```dart
import 'dart:convert';
import 'http/http.dart' as http;

Future<String?> sendChatMessage({
  required String userId,
  required String message,
  String? base64Image,
}) async {
  final url = Uri.parse('http://YOUR_SERVER_IP:8000/api/v1/chat');
  
  final body = {
    'user_id': userId,
    'message': message,
    if (base64Image != null) 'image': base64Image,
  };

  final response = await http.post(
    url,
    headers: {'Content-Type': 'application/json'},
    body: jsonEncode(body),
  );

  if (response.statusCode == 200) {
    final data = jsonDecode(response.body);
    return data['reply'];
  } else if (response.statusCode == 429) {
    print('Rate limit hit. Retry later.');
  }
  return null;
}
```

---

### 2. Separate Image Upload API: `POST /api/v1/upload-image`

Uploads an image via `multipart/form-data` and returns an `image_id`.

#### Request
- **Headers**: `Content-Type: multipart/form-data`
- **Body**: `file` (binary image data)

#### Response (`200 OK`)
```json
{
  "image_id": "a1b2c3d4-e5f6-7890-abcd-1234567890ab"
}
```

---

### 3. Health Check API: `GET /api/v1/health`

Verifies that the server is operational and the PyTorch classifier is loaded.

#### Response (`200 OK`)
```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes": [
    "Acne",
    "Actinic Keratosis",
    "Benign Tumors",
    "Bullous Diseases",
    "Candidiasis",
    "Drug Eruption",
    "Eczema",
    "Infestations & Bites",
    "Lichen",
    "Lupus",
    "Moles",
    "Psoriasis",
    "Rosacea",
    "Seborrheic Keratoses",
    "Skin Cancer",
    "Sun / Sunlight Damage",
    "Tinea (Fungal Infection)",
    "Unknown / Normal Skin",
    "Vascular Tumors",
    "Vasculitis",
    "Vitiligo",
    "Warts"
  ],
  "device": "cpu"
}
```

---

## 🛡️ Medical Safety & Escalation Logic

Located in `services/classifier.py`:

The safety guard is **hard-coded backend code**, ensuring medical safety regardless of user prompt input:

1. **High-Risk Class Escalation**: If the top predicted class is in `ESCALATION_CLASSES` (e.g. `Skin Cancer`, `Actinic Keratosis`), the classifier immediately flags `escalate = true`.
2. **Low-Confidence Escalation**: If prediction confidence is below `CONFIDENCE_THRESHOLD` (default: `0.60`), the classifier flags `escalate = true`.
3. **Escalation Result**: When `escalate = true`:
   - Product recommendation searches are **blocked**.
   - No products are suggested.
   - The user is instructed to consult a board-certified dermatologist in person.

---

## 🧪 Running Automated Tests

Execute the complete test suite (20 tests covering API endpoints, classifier escalation, tool calling, and rate limiting):

```bash
source venv/bin/activate
pytest tests/ -v
```
