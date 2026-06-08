#include <OneWire.h>
#include <DallasTemperature.h>
#include <Arduino_RouterBridge.h>
#include <Wire.h>
#include <Adafruit_BMP085.h>

#define TdsSensorPin A0
#define TempSensorPin 2
#define VREF 3.3f
#define SCOUNT 30
#define TEMP_RESOLUTION 9

OneWire oneWire(TempSensorPin);
DallasTemperature tempSensor(&oneWire);
Adafruit_BMP085 bmp;

int analogBuffer[SCOUNT];
int analogBufferTemp[SCOUNT];
int analogBufferIndex = 0;
int copyIndex = 0;
float averageVoltage = 0;
float tdsValue = 0;
float temperature = 25;
float pressureHpa = 0;
bool bufferFilled = false;
bool bmpFound = false;

unsigned long tempRequestTime = 0;
const unsigned long TEMP_CONVERSION_DELAY = 200;

int getMedianNum(int bArray[], int iFilterLen) {
  int bTab[iFilterLen];
  for (byte i = 0; i < iFilterLen; i++)
    bTab[i] = bArray[i];
  int i, j, bTemp;
  for (j = 0; j < iFilterLen - 1; j++) {
    for (i = 0; i < iFilterLen - j - 1; i++) {
      if (bTab[i] > bTab[i + 1]) {
        bTemp = bTab[i];
        bTab[i] = bTab[i + 1];
        bTab[i + 1] = bTemp;
      }
    }
  }
  if ((iFilterLen & 1) > 0) {
    bTemp = bTab[(iFilterLen - 1) / 2];
  } else {
    bTemp = (bTab[iFilterLen / 2] + bTab[iFilterLen / 2 - 1]) / 2;
  }
  return bTemp;
}

// RPC: returns "temp,tds,pressure_hpa"
String getSensorData() {
  String data = String((int)temperature) + "." + String(abs((int)(temperature * 10) % 10));
  data += "," + String((int)tdsValue);
  data += "," + String(pressureHpa, 2);
  return data;
}

void setup() {
  Bridge.begin();
  Monitor.begin();
  Serial.begin(115200);
  delay(5000);

  pinMode(TdsSensorPin, INPUT);

  // DS18B20
  tempSensor.begin();
  tempSensor.setResolution(TEMP_RESOLUTION);
  tempSensor.setWaitForConversion(false);

  Monitor.print("DS18B20 devices found: ");
  Monitor.println(tempSensor.getDeviceCount());

  // BMP180
  if (bmp.begin()) {
    bmpFound = true;
    Monitor.println("BMP180 found!");
  } else {
    Monitor.println("BMP180 not found — check wiring (SDA->A4, SCL->A5)");
  }

  Bridge.provide_safe("getSensorData", getSensorData);

  tempSensor.requestTemperatures();
  tempRequestTime = millis();
}

void loop() {
  unsigned long currentTime = millis();

  // non-blocking temp read
  if (currentTime - tempRequestTime >= TEMP_CONVERSION_DELAY) {
    float t = tempSensor.getTempCByIndex(0);
    if (t > -126.0f) {
      temperature = t;
    }
    tempSensor.requestTemperatures();
    tempRequestTime = millis();
  }

  // BMP180 pressure read every 2 seconds
  static unsigned long pressureTimepoint = millis();
  if (bmpFound && currentTime - pressureTimepoint > 2000U) {
    pressureTimepoint = currentTime;
    pressureHpa = bmp.readPressure() / 100.0f;  // Pa -> hPa
    Serial.print("Pressure: ");
    Serial.print(pressureHpa);
    Serial.println(" hPa");
  }

  // sample TDS every 40ms
  static unsigned long analogSampleTimepoint = millis();
  if (currentTime - analogSampleTimepoint > 40U) {
    analogSampleTimepoint = currentTime;
    analogBuffer[analogBufferIndex] = analogRead(TdsSensorPin);
    analogBufferIndex++;
    if (analogBufferIndex == SCOUNT) {
      analogBufferIndex = 0;
      bufferFilled = true;
    }
  }

  // compute TDS every 800ms, only once buffer is filled
  static unsigned long computeTimepoint = millis();
  if (currentTime - computeTimepoint > 800U && bufferFilled) {
    computeTimepoint = currentTime;

    for (copyIndex = 0; copyIndex < SCOUNT; copyIndex++) {
      analogBufferTemp[copyIndex] = analogBuffer[copyIndex];
    }

    averageVoltage = (float)getMedianNum(analogBufferTemp, SCOUNT) * VREF / 4096.0f;

    float compensationCoefficient = 1.0f + 0.02f * (temperature - 25.0f);
    float compensationVoltage = averageVoltage / compensationCoefficient;

    tdsValue = (133.42f * compensationVoltage * compensationVoltage * compensationVoltage
              - 255.86f * compensationVoltage * compensationVoltage
              + 857.39f * compensationVoltage) * 0.5f;

    Serial.print("Temp: ");
    Serial.print((int)temperature);
    Serial.print("C  TDS: ");
    Serial.print((int)tdsValue);
    Serial.print(" ppm  Pressure: ");
    Serial.print(pressureHpa);
    Serial.println(" hPa");

    Monitor.print("Temp: ");
    Monitor.print((int)temperature);
    Monitor.print("C  TDS: ");
    Monitor.print((int)tdsValue);
    Monitor.print(" ppm  Pressure: ");
    Monitor.print(pressureHpa);
    Monitor.println(" hPa");
  }
}
