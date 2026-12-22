/*
  KINETIC - "you lift i count"
  Fitness watch: Arduino Nano 33 BLE Sense Rev2 + Waveshare 1.69" Touch LCD (27057)

  - Home: KINETIC logo, START WORKOUT, STEPS, HISTORY
  - Set goal: choose reps per set before the workout starts
  - Workout: model detects the exercise (switches after 3 predictions in a row),
             accelerometer counts reps, a set is saved when you hit your rep goal
  - Steps: live step count with a progress arc (paused during workouts)
  - History: last 10 workouts, saved in flash so they survive power loss.
             Tap a workout to see every set and rep.
*/

#include <Fitness_Watch_inferencing.h>
#include <Arduino_BMI270_BMM150.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include <SPI.h>
#include <Wire.h>
#include <FlashIAP.h>
#include <Fonts/FreeSans9pt7b.h>
#include <Fonts/FreeSansBold9pt7b.h>
#include <Fonts/FreeSansBold12pt7b.h>
#include <Fonts/FreeSansBoldOblique9pt7b.h>
#include <Fonts/FreeSansBoldOblique12pt7b.h>
#include <Fonts/FreeSansBoldOblique18pt7b.h>
#include <Fonts/FreeSansBoldOblique24pt7b.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stddef.h>

// ===================== Pins =====================
#define TFT_CS    10
#define TFT_DC     7
#define TFT_RST    8
#define TFT_BL     9
#define TP_RST     4
#define TP_IRQ     3
#define TOUCH_ADDR 0x15

// ===================== Colours (RGB565) =====================
#define C_BLACK 0x0000
#define C_WHITE 0xFFFF
#define C_LIME  0x9FA3   // KINETIC lime green
#define C_CARD  0x3186   // dark grey history card
#define C_TRACK 0x2124   // empty part of the steps arc
#define C_GREY  0x8410

// ===================== Tunable settings =====================
constexpr float    MIN_CONFIDENCE   = 0.60f;  // ignore weaker predictions
constexpr int      SWITCH_STREAK    = 3;      // same exercise this many times in a row = switch

constexpr int      DEFAULT_REP_GOAL = 10;
constexpr int      MIN_REP_GOAL     = 1;
constexpr int      MAX_REP_GOAL     = 30;

constexpr float    REP_START_G      = 0.30f;  // arm must move this much to start a rep
constexpr float    REP_RETURN_G     = 0.10f;  // back near start = rep complete
constexpr uint32_t MIN_REP_MS       = 1000;   // fastest allowed rep
constexpr uint32_t MIN_LIFT_MS      = 300;    // shortest allowed lift phase
constexpr float    MOTION_GYRO_DPS  = 30.0f;  // above this = arm is moving
constexpr float    MOTION_ACCEL_G   = 0.12f;

constexpr float    STEP_HIGH_G      = 0.12f;
constexpr float    STEP_LOW_G       = 0.02f;
constexpr uint32_t STEP_MIN_MS      = 250;
constexpr uint32_t STEP_MAX_MS      = 2000;
constexpr int      STEPS_TO_CONFIRM = 4;
constexpr uint32_t STEP_GOAL        = 10000;  // full steps arc

constexpr int      SWIPE_MIN_PX     = 30;     // finger movement that counts as a swipe
constexpr uint32_t SET_BANNER_MS    = 1500;   // how long "SET COMPLETE!" shows

constexpr bool     DEBUG_REPS       = false;  // true = print rep signal for Serial Plotter

// ===================== Model setup =====================
constexpr float GRAVITY     = 9.80665f;
constexpr float MAX_ACCEL_G = 2.0f;

constexpr size_t AXES         = EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME;
constexpr size_t BUFFER_SIZE  = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
constexpr size_t SAMPLE_COUNT = BUFFER_SIZE / AXES;
constexpr size_t HOP          = (SAMPLE_COUNT >= 2) ? SAMPLE_COUNT / 2 : 1;

static float  inputBuffer[BUFFER_SIZE];
static float  history[SAMPLE_COUNT][6];
static size_t historyHead = 0;
static size_t historyFilled = 0;
static size_t samplesSinceClassify = 0;
static bool   classifyPending = false;
static int    axisMap[AXES];

static float modelValues[6] = {};
static float accelG[3]  = {};
static float gyroDps[3] = {};

// ===================== Display =====================
Adafruit_ST7789 tft = Adafruit_ST7789(TFT_CS, TFT_DC, TFT_RST);
constexpr int16_t SCREEN_W = 240;

struct FontChoice {
  const GFXfont *font;
  uint8_t size;
};

const FontChoice F_BIGNUM[]  = { { &FreeSansBoldOblique24pt7b, 2 }, { &FreeSansBoldOblique24pt7b, 1 }, { &FreeSansBoldOblique18pt7b, 1 } };
const FontChoice F_LOGO[]    = { { &FreeSansBoldOblique24pt7b, 1 }, { &FreeSansBoldOblique18pt7b, 1 } };
const FontChoice F_HEADING[] = { { &FreeSansBold12pt7b, 1 }, { &FreeSansBold9pt7b, 1 } };
const FontChoice F_BUTTON[]  = { { &FreeSansBoldOblique12pt7b, 1 }, { &FreeSansBoldOblique9pt7b, 1 } };
const FontChoice F_SMALL[]   = { { &FreeSans9pt7b, 1 }, { nullptr, 1 } };

struct Button {
  int16_t x, y, w, h;
  const char *label;
  bool filled;   // true = lime fill, false = white outline
};

const Button BTN_START   = { 20, 122, 200, 44, "START WORKOUT", true };
const Button BTN_STEPS   = { 20, 176, 200, 38, "STEPS",         false };
const Button BTN_HISTORY = { 20, 224, 200, 38, "HISTORY",       false };
const Button BTN_END     = { 22, 226, 196, 40, "END WORKOUT",   false };
const Button BTN_MINUS   = { 20, 180,  94, 38, "-",             false };
const Button BTN_PLUS    = { 126, 180, 94, 38, "+",             false };
const Button BTN_GO      = { 20, 228, 200, 40, "GO",            true };

enum Screen { SCREEN_HOME, SCREEN_GOAL, SCREEN_WORKOUT, SCREEN_STEPS, SCREEN_HISTORY, SCREEN_DETAIL };
Screen screen = SCREEN_HOME;

// ===================== Workout data (RAM, current workout) =====================
struct WorkoutSet {
  int exercise;   // label index, -1 = unknown
  int reps;
};

constexpr int MAX_SETS = 30;
WorkoutSet sets[MAX_SETS];
int setCount = 0;
int repsInSet = 0;
int repGoal = DEFAULT_REP_GOAL;
int currentExercise = -1;
int candidateExercise = -1;
int candidateStreak = 0;
uint32_t workoutStartSteps = 0;
uint32_t bannerUntil = 0;

// Rep detector state
float repSmooth[3], repBase[3], repEnergy[3];
bool  repFiltersReady = false;
int   repAxis = -1;
int   repDir = 0;
bool  repLifting = false;
uint32_t liftStartMs = 0;
uint32_t lastRepMs = 0;
uint32_t lastMotionMs = 0;

// What's currently drawn (to avoid redrawing every loop)
int  shownReps = -1;
int  shownExercise = -2;
int  shownSetNumber = -1;
bool shownBanner = false;

// ===================== Saved history (flash) =====================
constexpr int      MAX_HISTORY   = 10;
constexpr uint32_t HISTORY_MAGIC = 0x4B4E5431;  // "KNT1"

struct SavedSet {
  int8_t exercise;
  uint8_t reps;
};

struct SavedWorkout {
  uint16_t number;
  uint8_t setCount;
  uint8_t reserved;
  uint32_t stepsAtStart;
  SavedSet sets[MAX_SETS];
};

struct HistoryStore {
  uint32_t magic;
  uint8_t count;
  uint8_t repGoal;
  uint16_t nextNumber;
  SavedWorkout workouts[MAX_HISTORY];   // oldest first
  uint32_t checksum;
};

HistoryStore store;
mbed::FlashIAP flashIAP;
static uint8_t flashBuffer[4096] __attribute__((aligned(4)));

int historyScroll = 0;
int detailIndex = 0;   // 0 = newest workout

// ===================== Steps =====================
uint32_t steps = 0;
uint32_t shownSteps = 0xFFFFFFFF;
float stepSmooth = 1.0f, stepBase = 1.0f;
bool  stepFiltersReady = false;
bool  stepAbove = false;
uint32_t lastStepMs = 0;
int   pendingSteps = 0;

float alphaRepSmooth, alphaRepBase, alphaRepEnergy, alphaStepSmooth, alphaStepBase;
uint32_t intervalUs;
uint32_t nextSampleUs;

// =====================================================================
//                              Helpers
// =====================================================================
const char *exerciseName(int index) {
  if (index >= 0 && index < (int)EI_CLASSIFIER_LABEL_COUNT) {
    return ei_classifier_inferencing_categories[index];
  }
  return "Unknown";
}

void upperCopy(const char *src, char *out, size_t n) {
  size_t i = 0;
  for (; src[i] && i + 1 < n; i++) out[i] = toupper((unsigned char)src[i]);
  out[i] = '\0';
}

void formatWithCommas(uint32_t value, char *out, size_t n) {
  char tmp[16];
  snprintf(tmp, sizeof(tmp), "%lu", (unsigned long)value);
  const int len = strlen(tmp);
  size_t j = 0;
  for (int i = 0; i < len && j + 2 < n; i++) {
    out[j++] = tmp[i];
    const int remaining = len - 1 - i;
    if (remaining > 0 && remaining % 3 == 0) out[j++] = ',';
  }
  out[j] = '\0';
}

float lowPassAlpha(float cutoffHz) {
  const float dt = EI_CLASSIFIER_INTERVAL_MS / 1000.0f;
  const float rc = 1.0f / (2.0f * PI * cutoffHz);
  return dt / (rc + dt);
}

float accelToMetersPerSecondSquared(float valueInG) {
  if (valueInG > MAX_ACCEL_G) valueInG = MAX_ACCEL_G;
  if (valueInG < -MAX_ACCEL_G) valueInG = -MAX_ACCEL_G;
  return valueInG * GRAVITY;
}

int axisIndex(const char *name) {
  if (strcmp(name, "accX") == 0) return 0;
  if (strcmp(name, "accY") == 0) return 1;
  if (strcmp(name, "accZ") == 0) return 2;
  if (strcmp(name, "gyrX") == 0 || strcmp(name, "gyroX") == 0) return 3;
  if (strcmp(name, "gyrY") == 0 || strcmp(name, "gyroY") == 0) return 4;
  if (strcmp(name, "gyrZ") == 0 || strcmp(name, "gyroZ") == 0) return 5;
  return -1;
}

bool configureAxes() {
  char names[] = EI_CLASSIFIER_FUSION_AXES_STRING;
  size_t count = 0;
  for (char *name = strtok(names, " +,\t"); name != nullptr; name = strtok(nullptr, " +,\t")) {
    const int index = axisIndex(name);
    if (index < 0 || count >= AXES) return false;
    axisMap[count++] = index;
  }
  return count == AXES;
}

int setNumberFor(int exercise) {
  int n = 1;
  for (int i = 0; i < setCount; i++) {
    if (sets[i].exercise == exercise) n++;
  }
  return n;
}

// =====================================================================
//                          Text drawing
// =====================================================================
void textBounds(const char *s, const GFXfont *f, uint8_t size, int16_t &x1, int16_t &y1, uint16_t &w, uint16_t &h) {
  tft.setFont(f);
  tft.setTextSize(size);
  tft.getTextBounds(s, 0, 0, &x1, &y1, &w, &h);
}

// Centre text on cx, with its baseline at `baseline`
void drawText(const char *s, int16_t cx, int16_t baseline, const GFXfont *f, uint8_t size, uint16_t color) {
  int16_t x1, y1;
  uint16_t w, h;
  textBounds(s, f, size, x1, y1, w, h);
  const int16_t y = f ? baseline : baseline - 7 * size;   // built-in font draws from the top
  tft.setTextColor(color);
  tft.setCursor(cx - (int16_t)w / 2 - x1, y);
  tft.print(s);
}

void drawTextLeft(const char *s, int16_t x, int16_t baseline, const GFXfont *f, uint8_t size, uint16_t color) {
  tft.setFont(f);
  tft.setTextSize(size);
  tft.setTextColor(color);
  tft.setCursor(x, f ? baseline : baseline - 7 * size);
  tft.print(s);
}

FontChoice fitFont(const char *s, const FontChoice *options, int n, int16_t maxW) {
  for (int i = 0; i < n; i++) {
    int16_t x1, y1;
    uint16_t w, h;
    textBounds(s, options[i].font, options[i].size, x1, y1, w, h);
    if ((int16_t)w <= maxW) return options[i];
  }
  return options[n - 1];
}

void drawFitted(const char *s, int16_t cx, int16_t baseline, const FontChoice *opts, int n, int16_t maxW, uint16_t color) {
  const FontChoice c = fitFont(s, opts, n, maxW);
  drawText(s, cx, baseline, c.font, c.size, color);
}

void drawFittedLeft(const char *s, int16_t x, int16_t baseline, const FontChoice *opts, int n, int16_t maxW, uint16_t color) {
  const FontChoice c = fitFont(s, opts, n, maxW);
  drawTextLeft(s, x, baseline, c.font, c.size, color);
}

#define COUNT(a) (int)(sizeof(a) / sizeof(a[0]))

// =====================================================================
//                         Shared UI pieces
// =====================================================================
void drawButton(const Button &b) {
  const uint16_t textColor = b.filled ? C_BLACK : C_WHITE;
  if (b.filled) {
    tft.fillRoundRect(b.x, b.y, b.w, b.h, 9, C_LIME);
  } else {
    tft.fillRoundRect(b.x, b.y, b.w, b.h, 9, C_BLACK);
    tft.drawRoundRect(b.x, b.y, b.w, b.h, 9, C_WHITE);
    tft.drawRoundRect(b.x + 1, b.y + 1, b.w - 2, b.h - 2, 8, C_WHITE);
  }
  const FontChoice c = fitFont(b.label, F_BUTTON, COUNT(F_BUTTON), b.w - 16);
  int16_t x1, y1;
  uint16_t w, h;
  textBounds(b.label, c.font, c.size, x1, y1, w, h);
  const int16_t baseline = b.y + (b.h - (int16_t)h) / 2 - y1;
  drawText(b.label, b.x + b.w / 2, baseline, c.font, c.size, textColor);
}

bool isPressed(const Button &b, int x, int y) {
  const int pad = 8;
  return x >= b.x - pad && x <= b.x + b.w + pad && y >= b.y - pad && y <= b.y + b.h + pad;
}

void drawBackArrow() {
  for (int t = 0; t < 3; t++) {
    tft.drawLine(26 + t, 34, 36 + t, 24, C_WHITE);
    tft.drawLine(26 + t, 34, 36 + t, 44, C_WHITE);
  }
}

bool isBackPressed(int x, int y) {
  return y < 70;   // tap anywhere along the top of the screen
}

void drawHeader(const char *title) {
  drawBackArrow();
  drawFitted(title, 130, 42, F_HEADING, COUNT(F_HEADING), 170, C_WHITE);
}

void drawLogoMark(int16_t cx, int16_t bottom) {
  // three slanted lime bars of increasing height
  const int16_t barW = 7;
  const int16_t x0 = cx - 24;
  for (int i = 0; i < 3; i++) {
    const int16_t h = 10 + 8 * i;
    const int16_t s = h / 2;          // slant
    const int16_t xb = x0 + i * 14;
    tft.fillTriangle(xb, bottom, xb + barW, bottom, xb + barW + s, bottom - h, C_LIME);
    tft.fillTriangle(xb, bottom, xb + barW + s, bottom - h, xb + s, bottom - h, C_LIME);
  }
}

// =====================================================================
//                              Screens
// =====================================================================
void showSplash() {
  tft.fillScreen(C_BLACK);
  drawLogoMark(120, 100);
  drawFitted("KINETIC", 120, 150, F_LOGO, COUNT(F_LOGO), 200, C_WHITE);
  drawText("Starting...", 120, 190, &FreeSans9pt7b, 1, C_GREY);
}

// ---------- Home ----------
void showHome() {
  screen = SCREEN_HOME;
  tft.fillScreen(C_BLACK);
  drawLogoMark(120, 46);
  drawFitted("KINETIC", 120, 92, F_LOGO, COUNT(F_LOGO), 200, C_WHITE);
  drawText("you lift i count", 120, 112, &FreeSansBoldOblique9pt7b, 1, C_LIME);
  drawButton(BTN_START);
  drawButton(BTN_STEPS);
  drawButton(BTN_HISTORY);
}

// ---------- Rep goal ----------
void drawGoalValue() {
  char buf[8];
  snprintf(buf, sizeof(buf), "%d", repGoal);
  tft.fillRect(0, 60, SCREEN_W, 90, C_BLACK);
  drawFitted(buf, 120, 140, F_BIGNUM, COUNT(F_BIGNUM), 200, C_LIME);
}

void showGoal() {
  screen = SCREEN_GOAL;
  tft.fillScreen(C_BLACK);
  drawHeader("SET GOAL");
  drawGoalValue();
  drawFitted("REPS PER SET", 120, 170, F_HEADING, COUNT(F_HEADING), 210, C_WHITE);
  drawButton(BTN_MINUS);
  drawButton(BTN_PLUS);
  drawButton(BTN_GO);
}

// ---------- Workout ----------
void drawExerciseName() {
  tft.fillRect(0, 54, SCREEN_W, 32, C_BLACK);
  if (currentExercise >= 0) {
    char name[32];
    upperCopy(exerciseName(currentExercise), name, sizeof(name));
    drawFitted(name, 120, 78, F_HEADING, COUNT(F_HEADING), 216, C_WHITE);
  } else {
    drawFitted("DETECTING...", 120, 78, F_HEADING, COUNT(F_HEADING), 216, C_GREY);
  }
  shownExercise = currentExercise;
}

void drawRepCount() {
  char buf[8];
  snprintf(buf, sizeof(buf), "%d", repsInSet);
  tft.fillRect(0, 86, SCREEN_W, 80, C_BLACK);
  drawFitted(buf, 120, 160, F_BIGNUM, COUNT(F_BIGNUM), 210, C_LIME);
  shownReps = repsInSet;
}

void drawSetLine() {
  const bool banner = millis() < bannerUntil;
  const int setNumber = setNumberFor(currentExercise);
  tft.fillRect(0, 194, SCREEN_W, 28, C_BLACK);
  if (banner) {
    drawFitted("SET COMPLETE!", 120, 216, F_HEADING, COUNT(F_HEADING), 216, C_LIME);
  } else {
    char buf[16];
    snprintf(buf, sizeof(buf), "SET %d", setNumber);
    drawFitted(buf, 120, 216, F_HEADING, COUNT(F_HEADING), 216, C_WHITE);
  }
  shownBanner = banner;
  shownSetNumber = setNumber;
}

void drawWorkoutScreen() {
  tft.fillScreen(C_BLACK);
  drawHeader("WORKOUT");
  drawExerciseName();
  drawRepCount();
  drawText("REPS", 120, 188, &FreeSansBold12pt7b, 1, C_WHITE);
  drawSetLine();
  drawButton(BTN_END);
}

// ---------- Steps ----------
void drawStepsArc() {
  const int16_t cx = 120, cy = 238, r = 64, cap = 6;
  float fraction = (float)steps / (float)STEP_GOAL;
  if (fraction > 1.0f) fraction = 1.0f;
  const int litDeg = (int)(fraction * 180.0f);
  for (int a = 0; a <= 180; a += 2) {
    const float rad = (180 + a) * DEG_TO_RAD;
    const int16_t x = cx + (int16_t)(r * cosf(rad));
    const int16_t y = cy + (int16_t)(r * sinf(rad));
    tft.fillCircle(x, y, cap, (steps > 0 && a <= litDeg) ? C_LIME : C_TRACK);
  }
}

void drawStepsValue() {
  char buf[16];
  formatWithCommas(steps, buf, sizeof(buf));
  tft.fillRect(0, 56, SCREEN_W, 80, C_BLACK);
  drawFitted(buf, 120, 128, F_BIGNUM, COUNT(F_BIGNUM), 216, C_LIME);
  drawStepsArc();
  shownSteps = steps;
}

void showSteps() {
  screen = SCREEN_STEPS;
  tft.fillScreen(C_BLACK);
  drawHeader("STEPS");
  drawText("STEPS", 120, 160, &FreeSansBold12pt7b, 1, C_WHITE);
  char goal[24], num[16];
  formatWithCommas(STEP_GOAL, num, sizeof(num));
  snprintf(goal, sizeof(goal), "GOAL %s", num);
  drawText(goal, 120, 232, &FreeSans9pt7b, 1, C_GREY);
  drawStepsValue();
}

// ---------- History ----------
constexpr int16_t CARD_X = 18, CARD_W = 204, CARD_Y0 = 90, CARD_H = 52, CARD_GAP = 8;
constexpr int VISIBLE_CARDS = 3;

const SavedWorkout &workoutByIndex(int index) {   // 0 = newest
  return store.workouts[store.count - 1 - index];
}

void drawHistoryCards() {
  tft.fillRect(0, 86, SCREEN_W, 280 - 86, C_BLACK);
  if (store.count == 0) {
    drawText("No workouts yet", 120, 160, &FreeSans9pt7b, 1, C_GREY);
    return;
  }
  for (int v = 0; v < VISIBLE_CARDS; v++) {
    const int idx = historyScroll + v;
    if (idx >= store.count) break;
    const SavedWorkout &w = workoutByIndex(idx);
    const int16_t y = CARD_Y0 + v * (CARD_H + CARD_GAP);
    const bool newest = (idx == 0);
    tft.fillRoundRect(CARD_X, y, CARD_W, CARD_H, 10, newest ? C_WHITE : C_CARD);
    char title[20], sub[20];
    snprintf(title, sizeof(title), "Workout %02u", w.number);
    snprintf(sub, sizeof(sub), "%u set%s", w.setCount, w.setCount == 1 ? "" : "s");
    drawTextLeft(title, CARD_X + 12, y + 24, &FreeSansBold12pt7b, 1, newest ? C_BLACK : C_WHITE);
    drawTextLeft(sub, CARD_X + 12, y + 44, &FreeSans9pt7b, 1, newest ? C_BLACK : C_WHITE);
  }
  // small arrows when there are more workouts above/below
  if (historyScroll > 0) tft.fillTriangle(226, 96, 232, 96, 229, 90, C_GREY);
  if (historyScroll + VISIBLE_CARDS < store.count) tft.fillTriangle(226, 250, 232, 250, 229, 256, C_GREY);
}

void showHistory() {
  screen = SCREEN_HISTORY;
  tft.fillScreen(C_BLACK);
  drawHeader("HISTORY");
  drawFitted("Recent workouts", 120, 76, F_HEADING, COUNT(F_HEADING), 210, C_WHITE);
  drawHistoryCards();
}

void showDetail(int index) {
  screen = SCREEN_DETAIL;
  detailIndex = index;
  const SavedWorkout &w = workoutByIndex(index);
  tft.fillScreen(C_BLACK);

  char title[24];
  snprintf(title, sizeof(title), "WORKOUT %02u", w.number);
  drawHeader(title);

  char num[16], line[80];
  formatWithCommas(w.stepsAtStart, num, sizeof(num));
  snprintf(line, sizeof(line), "Steps at start: %s", num);
  drawFitted(line, 120, 70, F_SMALL, COUNT(F_SMALL), 210, C_GREY);

  int16_t y = 100;
  int totalReps = 0;
  for (int e = 0; e <= (int)EI_CLASSIFIER_LABEL_COUNT; e++) {
    const int exIdx = (e == (int)EI_CLASSIFIER_LABEL_COUNT) ? -1 : e;
    int reps[MAX_SETS];
    int n = 0;
    for (int s = 0; s < w.setCount; s++) {
      if (w.sets[s].exercise == exIdx) reps[n++] = w.sets[s].reps;
    }
    if (n == 0) continue;

    int len = snprintf(line, sizeof(line), "%d set%s:", n, n == 1 ? "" : "s");
    for (int i = 0; i < n; i++) {
      totalReps += reps[i];
      if (len >= (int)sizeof(line)) continue;
      len += snprintf(line + len, sizeof(line) - len, "%s%d", i ? ", " : " ", reps[i]);
    }

    if (y > 236) continue;   // out of room
    char name[32];
    upperCopy(exerciseName(exIdx), name, sizeof(name));
    drawTextLeft(name, 22, y, &FreeSansBold9pt7b, 1, C_LIME);
    drawFittedLeft(line, 22, y + 20, F_SMALL, COUNT(F_SMALL), 200, C_WHITE);
    y += 46;
  }

  snprintf(line, sizeof(line), "Total: %d reps", totalReps);
  drawText(line, 120, 262, &FreeSansBold9pt7b, 1, C_WHITE);
}

// =====================================================================
//                         Flash history
// =====================================================================
uint32_t historyChecksum(const HistoryStore &s) {
  const uint8_t *p = (const uint8_t *)&s;
  uint32_t sum = 5381;
  for (size_t i = 0; i < offsetof(HistoryStore, checksum); i++) sum = (sum << 5) + sum + p[i];
  return sum;
}

uint32_t historyAddress(uint32_t &sectorSize) {
  // Last sector of the Nano's internal flash
  const uint32_t start = flashIAP.get_flash_start();
  const uint32_t size = flashIAP.get_flash_size();
  sectorSize = flashIAP.get_sector_size(start + size - 1);
  return start + size - sectorSize;
}

void resetHistory() {
  memset(&store, 0, sizeof(store));
  store.magic = HISTORY_MAGIC;
  store.nextNumber = 1;
  store.repGoal = DEFAULT_REP_GOAL;
}

void loadHistory() {
  bool ok = false;
  if (flashIAP.init() == 0) {
    uint32_t sector;
    const uint32_t addr = historyAddress(sector);
    if (flashIAP.read(&store, addr, sizeof(store)) == 0) {
      ok = store.magic == HISTORY_MAGIC && store.count <= MAX_HISTORY &&
           store.checksum == historyChecksum(store);
    }
    flashIAP.deinit();
  }
  if (!ok) resetHistory();
  repGoal = (store.repGoal >= MIN_REP_GOAL && store.repGoal <= MAX_REP_GOAL) ? store.repGoal : DEFAULT_REP_GOAL;
  Serial.print("History loaded: ");
  Serial.print(store.count);
  Serial.println(" workouts");
}

bool saveHistory() {
  store.checksum = historyChecksum(store);
  if (flashIAP.init() != 0) return false;
  uint32_t sector;
  const uint32_t addr = historyAddress(sector);
  const uint32_t page = flashIAP.get_page_size();
  const size_t len = ((sizeof(store) + page - 1) / page) * page;
  bool ok = false;
  if (len <= sizeof(flashBuffer)) {
    memset(flashBuffer, 0xFF, len);
    memcpy(flashBuffer, &store, sizeof(store));
    ok = flashIAP.erase(addr, sector) == 0 && flashIAP.program(flashBuffer, addr, len) == 0;
  }
  flashIAP.deinit();
  Serial.println(ok ? "History saved to flash" : "History save FAILED");
  return ok;
}

void addWorkoutToHistory() {
  if (setCount == 0) {
    Serial.println("No sets - workout not saved");
    return;
  }
  if (store.count >= MAX_HISTORY) {   // drop the oldest
    memmove(&store.workouts[0], &store.workouts[1], sizeof(SavedWorkout) * (MAX_HISTORY - 1));
    store.count = MAX_HISTORY - 1;
  }
  SavedWorkout &w = store.workouts[store.count];
  memset(&w, 0, sizeof(w));
  w.number = store.nextNumber++;
  w.setCount = setCount;
  w.stepsAtStart = workoutStartSteps;
  for (int i = 0; i < setCount; i++) {
    w.sets[i].exercise = (int8_t)sets[i].exercise;
    w.sets[i].reps = (uint8_t)(sets[i].reps > 255 ? 255 : sets[i].reps);
  }
  store.count++;
  store.repGoal = repGoal;
  saveHistory();
}

// =====================================================================
//                              Touch
// =====================================================================
bool readTouch(int &x, int &y) {
  Wire.beginTransmission(TOUCH_ADDR);
  Wire.write(0x02);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)TOUCH_ADDR, (uint8_t)5) != 5) return false;

  uint8_t fingers = Wire.read();
  uint8_t xh = Wire.read(), xl = Wire.read();
  uint8_t yh = Wire.read(), yl = Wire.read();
  if (fingers == 0) return false;

  x = ((xh & 0x0F) << 8) | xl;
  y = ((yh & 0x0F) << 8) | yl;
  y = 279 - y;          // touch panel's Y is upside down compared to the screen
  if (y < 0) y = 0;
  return true;
}

void startWorkout();
void endWorkout();

void onTap(int x, int y) {
  switch (screen) {
    case SCREEN_HOME:
      if (isPressed(BTN_START, x, y)) showGoal();
      else if (isPressed(BTN_STEPS, x, y)) showSteps();
      else if (isPressed(BTN_HISTORY, x, y)) { historyScroll = 0; showHistory(); }
      break;

    case SCREEN_GOAL:
      if (isBackPressed(x, y)) showHome();
      else if (isPressed(BTN_MINUS, x, y) && repGoal > MIN_REP_GOAL) { repGoal--; drawGoalValue(); }
      else if (isPressed(BTN_PLUS, x, y) && repGoal < MAX_REP_GOAL) { repGoal++; drawGoalValue(); }
      else if (isPressed(BTN_GO, x, y)) startWorkout();
      break;

    case SCREEN_WORKOUT:
      if (isBackPressed(x, y) || isPressed(BTN_END, x, y)) endWorkout();
      break;

    case SCREEN_STEPS:
      if (isBackPressed(x, y)) showHome();
      break;

    case SCREEN_HISTORY:
      if (isBackPressed(x, y)) { showHome(); break; }
      for (int v = 0; v < VISIBLE_CARDS; v++) {
        const int idx = historyScroll + v;
        const int16_t cy = CARD_Y0 + v * (CARD_H + CARD_GAP);
        if (idx < store.count && x >= CARD_X && x <= CARD_X + CARD_W && y >= cy && y <= cy + CARD_H) {
          showDetail(idx);
          break;
        }
      }
      break;

    case SCREEN_DETAIL:
      if (isBackPressed(x, y)) showHistory();
      break;
  }
}

void onSwipe(int dy) {
  if (screen != SCREEN_HISTORY) return;
  const int maxScroll = store.count > VISIBLE_CARDS ? store.count - VISIBLE_CARDS : 0;
  if (dy < 0 && historyScroll < maxScroll) historyScroll++;   // finger moved up = show older
  else if (dy > 0 && historyScroll > 0) historyScroll--;
  else return;
  drawHistoryCards();
}

void serviceTouch() {
  static uint32_t lastPoll = 0;
  static bool down = false;
  static int startX = 0, startY = 0, lastX = 0, lastY = 0;
  if (millis() - lastPoll < 20) return;
  lastPoll = millis();

  int x, y;
  if (readTouch(x, y)) {
    if (!down) { down = true; startX = x; startY = y; }
    lastX = x;
    lastY = y;
  } else if (down) {               // finger lifted: decide tap or swipe
    down = false;
    const int dy = lastY - startY;
    if (abs(dy) > SWIPE_MIN_PX) onSwipe(dy);
    else onTap(startX, startY);
  }
}

// =====================================================================
//                         Workout logic
// =====================================================================
void resetRepDetector() {
  repAxis = -1;
  repDir = 0;
  repLifting = false;
}

void saveCurrentSet() {
  if (repsInSet <= 0) return;
  if (setCount < MAX_SETS) {
    sets[setCount++] = { currentExercise, repsInSet };
  }
  Serial.print("Set saved: ");
  Serial.print(exerciseName(currentExercise));
  Serial.print(" - ");
  Serial.print(repsInSet);
  Serial.println(" reps");
  repsInSet = 0;
  resetRepDetector();
}

void switchExercise(int newExercise) {
  if (currentExercise >= 0) {
    saveCurrentSet();   // reps so far belong to the previous exercise
  }
  // If nothing was detected yet, the reps already counted belong to the new exercise.
  currentExercise = newExercise;
  Serial.print("Exercise: ");
  Serial.println(exerciseName(newExercise));
}

void startWorkout() {
  setCount = 0;
  repsInSet = 0;
  currentExercise = -1;
  candidateExercise = -1;
  candidateStreak = 0;
  bannerUntil = 0;
  resetRepDetector();
  repFiltersReady = false;
  historyHead = 0;
  historyFilled = 0;
  samplesSinceClassify = 0;
  classifyPending = false;
  lastRepMs = 0;
  lastMotionMs = millis();
  workoutStartSteps = steps;

  screen = SCREEN_WORKOUT;
  drawWorkoutScreen();
  Serial.print("\nWorkout started, goal ");
  Serial.print(repGoal);
  Serial.println(" reps per set");
}

void endWorkout() {
  saveCurrentSet();          // keep a set that was in progress
  addWorkoutToHistory();
  stepFiltersReady = false;
  showHome();
}

void updateRepCounter(uint32_t nowMs) {
  float d[3];
  float dynMax = 0.0f;

  if (!repFiltersReady) {
    for (int i = 0; i < 3; i++) {
      repSmooth[i] = repBase[i] = accelG[i];
      repEnergy[i] = 0.0f;
    }
    repFiltersReady = true;
  }

  for (int i = 0; i < 3; i++) {
    repSmooth[i] += alphaRepSmooth * (accelG[i] - repSmooth[i]);
    repBase[i]   += alphaRepBase   * (repSmooth[i] - repBase[i]);
    d[i] = repSmooth[i] - repBase[i];
    repEnergy[i] += alphaRepEnergy * (d[i] * d[i] - repEnergy[i]);
    if (fabsf(d[i]) > dynMax) dynMax = fabsf(d[i]);
  }

  const float gyroMag = sqrtf(gyroDps[0] * gyroDps[0] + gyroDps[1] * gyroDps[1] + gyroDps[2] * gyroDps[2]);
  if (gyroMag > MOTION_GYRO_DPS || dynMax > MOTION_ACCEL_G) lastMotionMs = nowMs;

  if (repAxis < 0) {
    int best = 0;
    for (int i = 1; i < 3; i++) {
      if (repEnergy[i] > repEnergy[best]) best = i;
    }
    if (fabsf(d[best]) > REP_START_G) {
      repAxis = best;
      repDir = d[best] > 0 ? 1 : -1;
      repLifting = true;
      liftStartMs = nowMs;
    }
  } else {
    const float s = d[repAxis] * repDir;
    if (!repLifting && s > REP_START_G) {
      repLifting = true;
      liftStartMs = nowMs;
    } else if (repLifting && s < REP_RETURN_G) {
      repLifting = false;
      if (nowMs - liftStartMs >= MIN_LIFT_MS && nowMs - lastRepMs >= MIN_REP_MS) {
        repsInSet++;
        lastRepMs = nowMs;
      }
      if (repsInSet == 0) repAxis = -1;
    }
  }

  if (DEBUG_REPS) {
    Serial.print("dx:"); Serial.print(d[0]);
    Serial.print(" dy:"); Serial.print(d[1]);
    Serial.print(" dz:"); Serial.print(d[2]);
    Serial.print(" reps:"); Serial.println(repsInSet);
  }
}

void runClassification() {
  classifyPending = false;

  for (size_t k = 0; k < SAMPLE_COUNT; k++) {
    const size_t idx = (historyHead + k) % SAMPLE_COUNT;
    for (size_t axis = 0; axis < AXES; axis++) {
      inputBuffer[k * AXES + axis] = history[idx][axisMap[axis]];
    }
  }

  signal_t signal;
  if (numpy::signal_from_buffer(inputBuffer, BUFFER_SIZE, &signal) != 0) {
    Serial.println("Could not create the input signal.");
    return;
  }

  ei_impulse_result_t result = {};
  const EI_IMPULSE_ERROR error = run_classifier(&signal, &result, false);
  if (error != EI_IMPULSE_OK) {
    Serial.print("Classifier error: ");
    Serial.println((int)error);
    return;
  }

  int top = 0;
  for (size_t i = 1; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    if (result.classification[i].value > result.classification[top].value) top = (int)i;
  }

  // No idle class, so only trust predictions made while the arm is moving
  const bool moving = (millis() - lastMotionMs) < 1000;
  const bool confident = result.classification[top].value >= MIN_CONFIDENCE;

  if (moving && confident) {
    if (top == candidateExercise) candidateStreak++;
    else { candidateExercise = top; candidateStreak = 1; }
    if (candidateStreak >= SWITCH_STREAK && candidateExercise != currentExercise) {
      switchExercise(candidateExercise);
    }
  }

  if (!DEBUG_REPS) {
    Serial.print("Prediction: ");
    Serial.print(result.classification[top].label);
    Serial.print(" (");
    Serial.print(result.classification[top].value, 2);
    Serial.print(")");
    Serial.println(!moving ? " - resting, ignored" : (!confident ? " - low confidence" : ""));
  }
}

// =====================================================================
//                         Step counting
// =====================================================================
void updateStepCounter(uint32_t nowMs) {
  const float mag = sqrtf(accelG[0] * accelG[0] + accelG[1] * accelG[1] + accelG[2] * accelG[2]);

  if (!stepFiltersReady) {
    stepSmooth = stepBase = mag;
    stepAbove = false;
    pendingSteps = 0;
    stepFiltersReady = true;
  }

  stepSmooth += alphaStepSmooth * (mag - stepSmooth);
  stepBase   += alphaStepBase   * (stepSmooth - stepBase);
  const float d = stepSmooth - stepBase;

  if (!stepAbove && d > STEP_HIGH_G) {
    stepAbove = true;
    const uint32_t gap = nowMs - lastStepMs;
    if (gap >= STEP_MIN_MS) {
      if (gap <= STEP_MAX_MS) {
        pendingSteps++;
        if (pendingSteps == STEPS_TO_CONFIRM) steps += STEPS_TO_CONFIRM;
        else if (pendingSteps > STEPS_TO_CONFIRM) steps++;
      } else {
        pendingSteps = 1;
      }
      lastStepMs = nowMs;
    }
  } else if (stepAbove && d < STEP_LOW_G) {
    stepAbove = false;
  }
}

// =====================================================================
//                         Sensor sampling
// =====================================================================
bool readSensors() {
  static bool haveAccel = false;
  static bool haveGyro = false;

  if (IMU.accelerationAvailable()) {
    float x, y, z;
    if (IMU.readAcceleration(x, y, z)) {
      accelG[0] = x; accelG[1] = y; accelG[2] = z;
      modelValues[0] = accelToMetersPerSecondSquared(x);
      modelValues[1] = accelToMetersPerSecondSquared(y);
      modelValues[2] = accelToMetersPerSecondSquared(z);
      haveAccel = true;
    }
  }
  if (IMU.gyroscopeAvailable()) {
    float x, y, z;
    if (IMU.readGyroscope(x, y, z)) {
      gyroDps[0] = x; gyroDps[1] = y; gyroDps[2] = z;
      modelValues[3] = x; modelValues[4] = y; modelValues[5] = z;
      haveGyro = true;
    }
  }
  return haveAccel && haveGyro;
}

void takeSample() {
  if (!readSensors()) return;
  const uint32_t nowMs = millis();

  if (screen == SCREEN_WORKOUT) {
    for (int i = 0; i < 6; i++) history[historyHead][i] = modelValues[i];
    historyHead = (historyHead + 1) % SAMPLE_COUNT;
    if (historyFilled < SAMPLE_COUNT) historyFilled++;
    samplesSinceClassify++;
    if (historyFilled == SAMPLE_COUNT && samplesSinceClassify >= HOP) {
      classifyPending = true;
      samplesSinceClassify = 0;
    }
    updateRepCounter(nowMs);
  } else {
    updateStepCounter(nowMs);
  }
}

void serviceSampling() {
  int caughtUp = 0;
  while ((int32_t)(micros() - nextSampleUs) >= 0) {
    takeSample();
    nextSampleUs += intervalUs;
    if (++caughtUp >= 10) {
      if ((int32_t)(micros() - nextSampleUs) >= 0) nextSampleUs = micros() + intervalUs;
      break;
    }
  }
}

// =====================================================================
//                         Setup / loop
// =====================================================================
void haltWithError(const char *msg) {
  Serial.println(msg);
  tft.fillScreen(C_BLACK);
  drawText("ERROR", 120, 120, &FreeSansBold12pt7b, 1, C_LIME);
  drawFitted(msg, 120, 150, F_SMALL, COUNT(F_SMALL), 220, C_WHITE);
  while (true) delay(1000);
}

void setup() {
  Serial.begin(115200);   // no waiting for Serial, so it runs on battery

  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);
  tft.init(240, 280);
  tft.setRotation(0);
  tft.setTextWrap(false);
  showSplash();

  if (!configureAxes()) haltWithError("Unsupported model axes");
  if (!IMU.begin()) haltWithError("Motion sensor failed");

  pinMode(TP_IRQ, INPUT);
  pinMode(TP_RST, OUTPUT);
  digitalWrite(TP_RST, LOW);  delay(10);
  digitalWrite(TP_RST, HIGH); delay(50);
  Wire.begin();
  Wire.beginTransmission(TOUCH_ADDR);
  Wire.write(0xFE);   // disable touch auto-sleep
  Wire.write(0x01);
  Wire.endTransmission();

  loadHistory();

  alphaRepSmooth  = lowPassAlpha(2.5f);
  alphaRepBase    = lowPassAlpha(0.15f);
  alphaRepEnergy  = lowPassAlpha(0.5f);
  alphaStepSmooth = lowPassAlpha(4.0f);
  alphaStepBase   = lowPassAlpha(0.3f);

  intervalUs = (uint32_t)lroundf(EI_CLASSIFIER_INTERVAL_MS * 1000.0f);
  nextSampleUs = micros();

  delay(600);   // let the splash show briefly
  showHome();
}

void loop() {
  serviceSampling();
  serviceTouch();

  if (screen == SCREEN_WORKOUT) {
    if (classifyPending) runClassification();

    // Set complete when the rep goal is reached
    if (repsInSet >= repGoal) {
      saveCurrentSet();
      bannerUntil = millis() + SET_BANNER_MS;
    }

    if (repsInSet != shownReps) drawRepCount();
    if (currentExercise != shownExercise) drawExerciseName();
    const bool banner = millis() < bannerUntil;
    if (banner != shownBanner || setNumberFor(currentExercise) != shownSetNumber) drawSetLine();
  } else if (screen == SCREEN_STEPS) {
    if (steps != shownSteps) drawStepsValue();
  }
}