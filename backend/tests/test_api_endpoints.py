import sys
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import httpx
from backend.app.main import app

async def run_api_tests():
    print("Testing API endpoints using ASGI In-Memory Transport...")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Health check
        res = await client.get("/api/health")
        print("1. /api/health ->", res.status_code, res.json())
        assert res.status_code == 200

        # 2. Sample catalog
        res = await client.get("/api/samples")
        samples = res.json()
        print("2. /api/samples ->", res.status_code, f"Found {len(samples)} samples")
        assert res.status_code == 200
        assert len(samples) >= 4

        # 3. Load Sample ResNet18
        res = await client.post("/api/samples/load/resnet18_onnx")
        print("3. /api/samples/load/resnet18_onnx ->", res.status_code, res.json().get("architecture"))
        assert res.status_code == 200
        session_id = res.json()["session_id"]
        assert session_id is not None

        # 4. Start Compression (Balanced)
        res = await client.post("/api/compress", json={"session_id": session_id, "level": "balanced"})
        print("4. /api/compress ->", res.status_code, res.json())
        assert res.status_code == 200

        # 5. Poll Progress until complete
        for _ in range(25):
            await asyncio.sleep(0.5)
            res = await client.get(f"/api/compress/{session_id}/progress")
            prog = res.json()
            if prog.get("is_complete"):
                print(f"5. Compression finished! Stage: {prog.get('stage')}, 100%")
                break

        # 6. Fetch Results
        res = await client.get(f"/api/compress/{session_id}/results")
        print("6. /api/compress/results ->", res.status_code)
        assert res.status_code == 200
        result_data = res.json()
        print("   Actual model reduction:", result_data["actual_model_reduction_percentage"], "%")
        print("   Storage saved:", result_data["storage_saved_mb"], "MB")

        # 7. Download endpoint check
        res = await client.get(f"/api/download/{session_id}")
        print("7. /api/download ->", res.status_code, "Bytes received:", len(res.content))
        assert res.status_code == 200
        assert len(res.content) > 1000

        # 8. Check Static Frontend
        res = await client.get("/")
        print("8. / (Root Frontend HTML) ->", res.status_code, "HTML title present:", "<title>EdgePlantAI" in res.text)
        assert res.status_code == 200
        assert "<title>EdgePlantAI" in res.text

    print("\nALL API ENDPOINTS TESTED AND VERIFIED SUCCESSFULLY!")

if __name__ == "__main__":
    asyncio.run(run_api_tests())

