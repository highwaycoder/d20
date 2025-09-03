// Single-file C++ + raylib port of the Three.js D20 demo
// Build (Linux/Mac): g++ d20_raylib.cpp -o d20 -O2 -std=c++17 -lraylib -lm
// Build (Windows, MinGW): g++ d20_raylib.cpp -o d20.exe -O2 -std=c++17 -lraylib -lopengl32 -lgdi32 -lwinmm
// Requires raylib 4.5+ (tested on 5.0). 
// No external deps.

// turn off all warnings for raylib header files
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#include <raylib.h>
#include <raymath.h>
#include <rlgl.h>
#pragma GCC diagnostic pop
#include <vector>
#include <string>
#include <cmath>
#include <cstdio>

// ---------------- Config ----------------
struct Config {
    float pixelSize = 10.0f;
    float d20Radius = 15.0f;
    float labelScale = 16.0f;        // world units
    float lineWidth = 1.0f;          // OpenGL line width support is spotty; raylib wires are thin
    int   rollDuration = 2000;       // ms
    int   stopDuration = 3000;       // ms
    float initialScale = 1.2f;
    float gravity = 0.002f;
    float groundLevel = 0.0f;
    int   flashDuration = 500;       // ms
    Color flashColor = RED;
    int   labelCanvasSize = 64;      // px
    int   labelFontSize = 42;        // px
    Color labelTextColor = WHITE;
    Color backgroundColor = { 26, 26, 26, 255 }; // matches CRT gray
    int   faceNumbers[20] = {9,6,16,3,19,14,11,1,17,8,18,5,15,12,2,4,13,7,10,20};
    float initialAngularVelocity = 1.0f;
    float angularVelocityDamping = 0.98f;
    float bounceSpeed = 0.05f;
    float bounceDamping = -0.6f;
    float pixelHeightRatio = 2.0f;
} cfg;

// -------------- Icosahedron Mesh + Face Data --------------
struct FaceInfo {
    Vector3 a, b, c;   // vertices
    Vector3 center;    // face center (world-space when combined with model matrix ~ here just local)
    Vector3 normal;    // face normal (outward)
};

static Mesh GenIcosahedronMesh(float radius, std::vector<FaceInfo>& facesOut) {
    const float phi = (1.0f + sqrtf(5.0f)) * 0.5f; // golden ratio

    std::vector<Vector3> v = {
        {-1,  phi, 0}, { 1,  phi, 0}, {-1, -phi, 0}, { 1, -phi, 0},
        {0, -1,  phi}, {0,  1,  phi}, {0, -1, -phi}, {0,  1, -phi},
        { phi, 0, -1}, { phi, 0,  1}, {-phi, 0, -1}, {-phi, 0,  1}
    };

    // Normalize and scale to radius
    for (auto& p : v) p = Vector3Scale(Vector3Normalize(p), radius);

    // 20 triangular faces (indices into v)
    std::vector<Vector3> tris = {
        {0,11,5}, {0,5,1}, {0,1,7}, {0,7,10}, {0,10,11},
        {1,5,9}, {5,11,4}, {11,10,2}, {10,7,6}, {7,1,8},
        {3,9,4}, {3,4,2}, {3,2,6}, {3,6,8}, {3,8,9},
        {4,9,5}, {2,4,11}, {6,2,10}, {8,6,7}, {9,8,1}
    };

    // Fill Mesh
    Mesh m;
    m.triangleCount = (int)tris.size();
    m.vertexCount = m.triangleCount * 3;
    m.vertices = (float*)MemAlloc(m.vertexCount * 3 * sizeof(float));
    m.texcoords = (float*)MemAlloc(m.vertexCount * 2 * sizeof(float));
    m.normals  = (float*)MemAlloc(m.vertexCount * 3 * sizeof(float));

    facesOut.clear(); facesOut.reserve(tris.size());

    int vi = 0, ti = 0, ni = 0;
    for (auto t : tris) {
        Vector3 a = v[t.x], b = v[t.y], c = v[t.z];
        Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b,a), Vector3Subtract(c,a)));
        Vector3 center = Vector3Scale(Vector3Add(Vector3Add(a,b), c), 1.0f/3.0f);
        facesOut.push_back({a,b,c, center, n});
        Vector3 vv[3] = { a, b, c };
        for (int k=0;k<3;k++) {
            m.vertices[vi++] = vv[k].x; m.vertices[vi++] = vv[k].y; m.vertices[vi++] = vv[k].z;
            // fake spherical UVs (not used, but required by raylib draw)
            Vector3 nn = Vector3Normalize(vv[k]);
            float u = 0.5f + atan2f(nn.z, nn.x)/(2.0f*PI);
            float vtx = 0.5f - asinf(nn.y)/PI;
            m.texcoords[ti++] = u; m.texcoords[ti++] = vtx;
            m.normals[ni++] = n.x; m.normals[ni++] = n.y; m.normals[ni++] = n.z;
        }
    }

    UploadMesh(&m, false);
    return m;
}

// -------------- Labels --------------
struct Label {
    Texture2D tex;
    Vector3 pos;      // world-space face center * 1.1
    Vector3 normal;   // face normal
    int number;       // face value
    Color tint;       // base tint
    bool visible;     // facing camera
};

static Texture2D MakeNumberTexture(int number, int sizePx, int fontPx, Color bg, Color fg) {
    Image img = GenImageColor(sizePx, sizePx, bg);
    // Use default font; draw centered
    Font f = GetFontDefault();
    char buf[8]; snprintf(buf, sizeof(buf), "%d", number);
    Vector2 textSz = MeasureTextEx(f, buf, (float)fontPx, 0);
    Vector2 pos = {(float)sizePx/2 - textSz.x/2, (float)sizePx/2 - textSz.y/2};
    ImageDrawTextEx(&img, f, buf, pos, (float)fontPx, 0, fg);
    Texture2D t = LoadTextureFromImage(img);
    UnloadImage(img);
    return t;
}

// -------------- Animation State --------------
struct Animation {
    bool isRolling = false;
    double rollStart = 0.0;
    double stopStart = 0.0;
    Vector3 angularVel = {0,0,0};
    float currentScale = 0.0f; // used as squash amount (like JS currentScale accumulated)
    float verticalSpeed = 0.0f;
    int flashedFace = -1; // index into labels vector
    double flashStart = 0.0;
} anim;

// Compute facing face index given camera pos
static int ComputeFacingFace(const std::vector<Label>& labels, const Camera3D& cam){
    Vector3 camPos = cam.position;
    float best = -1e9f; int bestIdx = 0;
    for (int i=0;i<(int)labels.size();++i){
        Vector3 dir = Vector3Normalize(Vector3Subtract(camPos, labels[i].pos));
        float dot = Vector3DotProduct(labels[i].normal, dir);
        if (dot > best){ best = dot; bestIdx = i; }
    }
    return bestIdx;
}

static void StartRoll(void) {
    anim.isRolling = true;
    anim.rollStart = GetTime()*1000.0;
    anim.angularVel = {(GetRandomValue(-100,100)/100.0f)*cfg.initialAngularVelocity,
                       (GetRandomValue(-100,100)/100.0f)*cfg.initialAngularVelocity,
                       (GetRandomValue(-100,100)/100.0f)*cfg.initialAngularVelocity};
    anim.currentScale = 0.0f;
    anim.verticalSpeed = cfg.bounceSpeed;
    anim.flashedFace = -1;
}

int main(){
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1200, 800, "D20 Roller");

    Camera3D cam;
    cam.position = { 100, 100, 100 };
    cam.target   = { 0, 0, 0 };
    cam.up       = { 0, 1, 0 };
    cam.fovy     = 100.0f; // ignored for ortho
    cam.projection = CAMERA_ORTHOGRAPHIC;

    std::vector<FaceInfo> faces;
    Mesh icoMesh = GenIcosahedronMesh(cfg.d20Radius, faces);
    Model model = LoadModelFromMesh(icoMesh);

    // Inner solid d20 (slightly smaller)
    std::vector<FaceInfo> facesInner;
    Mesh innerMesh = GenIcosahedronMesh(cfg.d20Radius - 0.1f, facesInner);
    Model innerModel = LoadModelFromMesh(innerMesh);
    innerModel.materials[0].maps[MATERIAL_MAP_DIFFUSE].color = {34,34,34,255};

    // Labels
    std::vector<Label> labels; labels.reserve(20);
    for (int i=0;i<20;i++){
        Texture2D t = MakeNumberTexture(cfg.faceNumbers[i], cfg.labelCanvasSize, cfg.labelFontSize, cfg.backgroundColor, cfg.labelTextColor);
        Vector3 pos = Vector3Scale(faces[i].center, 1.1f);
        labels.push_back({ t, pos, faces[i].normal, cfg.faceNumbers[i], WHITE, true });
    }

    // Render targets & shaders for post-process
    RenderTexture2D rtScene = LoadRenderTexture(GetScreenWidth(), GetScreenHeight());
    RenderTexture2D rtPixel = LoadRenderTexture(GetScreenWidth(), GetScreenHeight());


    // State
    Vector3 rotation = { GetRandomValue(0, 628)/100.0f, GetRandomValue(0, 628)/100.0f, GetRandomValue(0, 628)/100.0f };
    StartRoll(); // auto-roll once

    while (!WindowShouldClose()){
        // Resize handling
        if (IsWindowResized()){
            UnloadRenderTexture(rtScene); UnloadRenderTexture(rtPixel);
            rtScene = LoadRenderTexture(GetScreenWidth(), GetScreenHeight());
            rtPixel = LoadRenderTexture(GetScreenWidth(), GetScreenHeight());
        }

        // Input
        if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON) && !anim.isRolling) StartRoll();

        // Animation step
        double nowMs = GetTime()*1000.0;
        if (anim.isRolling){
            double t = (nowMs - anim.rollStart) / (double)cfg.rollDuration;
            if (t < 1.0){
                rotation.x += anim.angularVel.x * (float)(1.0 - t);
                rotation.y += anim.angularVel.y * (float)(1.0 - t);
                rotation.z += anim.angularVel.z * (float)(1.0 - t);
                anim.angularVel = Vector3Scale(anim.angularVel, cfg.angularVelocityDamping);
                anim.verticalSpeed -= cfg.gravity;
                anim.currentScale += anim.verticalSpeed;
                if (anim.currentScale < cfg.groundLevel){
                    anim.currentScale = cfg.groundLevel;
                    anim.verticalSpeed *= cfg.bounceDamping;
                }
            } else {
                anim.isRolling = false;
                anim.stopStart = nowMs;
                int faceIdx = ComputeFacingFace(labels, cam);
                anim.flashedFace = faceIdx;
                anim.flashStart = nowMs;
            }
        } else {
            if (nowMs - anim.stopStart > cfg.stopDuration){
                rotation.x += 0.01f; rotation.y += 0.005f; rotation.z += 0.007f;
            }
        }

        for (int i=0;i<20;i++){
            auto & label = labels[i];
            // rotate pos by rotation
            Matrix Mrot = MatrixRotateXYZ({rotation.x, rotation.y, rotation.z});
            float s = cfg.initialScale - anim.currentScale;
            Matrix Msca = MatrixScale(s, s, s);
            Matrix M = MatrixMultiply(Mrot, Msca);
            label.pos = Vector3Transform(faces[i].center, M);
            // offset slightly outwards along normal 
            Vector3 n = Vector3Transform(faces[i].normal, Mrot);
            label.pos = Vector3Add(label.pos, Vector3Scale(Vector3Normalize(n), 1.5f * s));
            Vector3 dir = Vector3Normalize(Vector3Subtract(cam.position, label.pos));
            label.visible = (Vector3DotProduct(n, dir) > 0.0f);
        }

        // --- Render 3D to rtScene ---
        BeginTextureMode(rtScene);
            ClearBackground(cfg.backgroundColor);
            BeginMode3D(cam);
                // Apply overall squash/scale
                Matrix Mrot = MatrixRotateXYZ({rotation.x, rotation.y, rotation.z});
                float s = cfg.initialScale - anim.currentScale;
                Matrix Msca = MatrixScale(s, s, s);
                Matrix M = MatrixMultiply(Mrot, Msca);

                // Draw inner solid
                rlPushMatrix(); rlMultMatrixf(MatrixToFloat(M));
                DrawModel(innerModel, {0,0,0}, 1.0f, DARKGRAY);
                // Wireframe overlay
                DrawModelWires(innerModel, {0,0,0}, 1.0f, WHITE);
                rlPopMatrix();

                // Labels as billboards
                for (size_t i=0;i<labels.size();++i){
                    auto& label = labels[i]; if (!label.visible) continue;
                    Color tint = label.tint;
                    if ((int)i == anim.flashedFace){
                        if (nowMs - anim.flashStart < cfg.flashDuration) tint = cfg.flashColor;
                    }
                    // Billboard size: world units -> convert via distance (orthographic so stable)
                    float size = cfg.labelScale * s / 5.f; // tweak factor for world units
                    DrawBillboard(cam, label.tex, label.pos, size, tint);
                }
            EndMode3D();
        EndTextureMode();

        // --- Pass 1: Pixelate ---
        BeginTextureMode(rtPixel);
            ClearBackground(BLACK);
            DrawTextureRec(rtScene.texture, {0,0,(float)rtScene.texture.width, -(float)rtScene.texture.height}, {0,0}, WHITE);
        EndTextureMode();

        // --- Pass 2: CRT to screen ---
        BeginDrawing();
            ClearBackground(BLACK);
            DrawTextureRec(rtPixel.texture, {0,0,(float)rtPixel.texture.width, -(float)rtPixel.texture.height}, {0,0}, WHITE);

            // Tiny HUD
            DrawText("Click to roll the D20", 16, 16, 20, Color{200,255,200,255});
            if (anim.flashedFace >= 0) {
                DrawText(TextFormat("Result: %d", labels[anim.flashedFace].number), 16, 44, 20, Color{255,220,180,255});
            }
        EndDrawing();
    }

    // Cleanup
    for (auto& L : labels) UnloadTexture(L.tex);
    UnloadModel(innerModel);
    UnloadModel(model);
    UnloadRenderTexture(rtScene);
    UnloadRenderTexture(rtPixel);
    CloseWindow();
    return 0;
}
