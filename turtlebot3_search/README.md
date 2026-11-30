# turtlebot3_search

ROS-2-Paket für den ersten Meilenstein der visuellen Suche: Ein konfiguriertes
Farbfeld in Kamerabildern erkennen, seine geschätzte Position auf die Bodenebene
der Karte projizieren, die Position gegen die Karte prüfen und in RViz markieren.
Die Nodes fahren den Roboter **nicht** autonom. `/search/next_goal` ist zunächst
nur ein Kandidatenziel zum Prüfen und späteren Anschluss an Nav2.

Alle Nodes, Bildverarbeitung und Ergebnisverarbeitung laufen auf dem Remote-PC.
Auf dem TurtleBot müssen die Kamera- und TF-Daten über ROS 2 erreichbar sein.

## Nodes und Datenfluss

```text
/camera/image_raw ─┐
/camera/camera_info ├─> visual_detector
/tf, /tf_static ───┘       │ /search/detections (JSON in std_msgs/String)
                            ├─> search_planner <─ /map
                            │       ├─ /search/markers (visualization_msgs/MarkerArray)
                            │       └─ /search/next_goal (geometry_msgs/PoseStamped)
                            └─> search_coordinator
                                    └─ /search/status (JSON in std_msgs/String)
```

### `visual_detector`

Wandelt das Bild in HSV um, sucht externe Konturen im eingestellten HSV-Bereich
und berechnet den Mittelpunkt jeder ausreichend großen Kontur. Dieser Bildpunkt
wird mit den intrinsischen Kameradaten zu einem Kamerastrahl und mit TF in das
`map`-Koordinatensystem transformiert. Der Strahl wird mit der Ebene `z = 0`
geschnitten. Es werden nur erfolgreiche Projektionen veröffentlicht.

Nachricht auf `/search/detections`:

```json
{
  "frame_id": "map",
  "detections": [
    {
      "color": "green",
      "confidence": 0.02,
      "pixel": {"x": 315.5, "y": 401.0},
      "map": {"x": 1.25, "y": -0.70, "z": 0.0}
    }
  ]
}
```

`confidence` ist der Flächenanteil der Kontur am gesamten Bild und **keine**
Wahrscheinlichkeit, dass die Klassifikation korrekt ist.

### `search_planner`

Prüft die erkannten Koordinaten gegen die jeweils letzte `OccupancyGrid`-Karte.
Nur bekannte freie Zellen (Belegungswert von `0` bis kleiner `free_max`) werden
angenommen. Wiederholte Treffer derselben Farbe innerhalb des
`duplicate_radius_m` werden verworfen. Ein angenommener Fund wird als farbige
Kugel veröffentlicht und als `PoseStamped` auf `/search/next_goal` ausgegeben.
Dieser Prototyp plant noch keine Flächenabdeckung und sendet keine Nav2-Aktion.

### `search_coordinator`

Sammelt eindeutige Erkennungen und vom Planner bestätigte Kandidaten. Der
JSON-Status auf `/search/status` enthält den Zustand, die Fundzahlen pro Farbe
sowie das jüngste Kandidatenziel. Das ist zunächst ein leicht prüfbarer
Fortschrittskanal für die spätere Suchzustandsmaschine.

## Libraries

| Library / ROS-Paket | Verwendung |
|---|---|
| `rclpy` | ROS-2-Nodes, Parameter, Publisher, Subscriber und Event-Loop |
| `sensor_msgs` | Kamera- und Kalibrierungsnachrichten (`Image`, `CameraInfo`) |
| `cv_bridge` | Konvertierung von `sensor_msgs/Image` in ein OpenCV-Bild |
| `python3-opencv` (`cv2`) | BGR-zu-HSV-Konvertierung, Farbmaske und Konturerkennung |
| `tf2_ros` | Transformation des Kamerastrahls vom optischen Kamerarahmen nach `map` |
| `nav_msgs` | Empfang der Karte als `OccupancyGrid` |
| `builtin_interfaces` | Typ des ROS-Zeitstempels für die zeitgenaue TF-Abfrage |
| `geometry_msgs` | Kandidatenposition als `PoseStamped` |
| `visualization_msgs` | Fundmarkierungen als `MarkerArray` für RViz |
| `std_msgs` | JSON-Payloads in `String` für Erkennungen und Status |
| `json`, `math` | Serialisierung, Validierung und geometrische Berechnungen |
| `numpy` | Formatieren des Bildpunkts, der Intrinsics und der Verzerrungswerte für OpenCV |

Die ROS-Nachrichtenpakete werden über `package.xml` deklariert; `cv2` und
`cv_bridge` müssen außerdem für die ROS-Python-Umgebung installiert sein.

## Wichtige Funktionen und Variablen

### `visual_detector.py`

| Name | Bedeutung |
|---|---|
| `VisualDetector._on_camera_info(msg)` | Speichert die zuletzt empfangenen Kameraintrinsics. |
| `VisualDetector._on_image(msg)` | Erzeugt HSV-Maske, findet Konturen, projiziert Bildmittelpunkte und publiziert JSON. |
| `VisualDetector._project_pixel_to_floor(...)` | Berechnet den Kamerastrahl aus `CameraInfo.k`, transformiert ihn nach `map` und schneidet ihn mit `z = 0`. |
| `camera_info` | Zuletzt empfangene `CameraInfo`; wird zur Pixelprojektion benötigt. |
| `hsv_lower`, `hsv_upper` | Untere und obere HSV-Grenzen, jeweils `[H, S, V]`. |
| `min_area_px` | Kleinste Konturfläche, die als Farbfeldkandidat gilt. |
| `max_detections` | Maximale Zahl der Treffer pro Kamerabild. |
| `color_label` | Textetikett für Treffer dieser Detector-Instanz, standardmäßig `green`. |
| `map_frame` | Zielkoordinatenrahmen, standardmäßig `map`. |

### `geometry_utils.py`

| Name | Bedeutung |
|---|---|
| `rotate_vector(vector, quaternion)` | Gemeinsame, von Detector und Planner genutzte Quaternion-Rotation für 3-D-Vektoren. |

Die Projektion setzt einen horizontalen Boden bei `z = 0` im Kartenrahmen, korrekt
kalibrierte Intrinsics und Distortion-Werte aus `CameraInfo` sowie eine gültige
TF-Kette `map` → Kamerarahmen voraus.
Wird die Projektion nicht berechnet, wird kein Treffer publiziert. Bei Bedarf
muss die Bodenhöhe als Parameter ergänzt werden.

### `search_planner.py`

| Name | Bedeutung |
|---|---|
| `SearchPlanner._on_map(msg)` | Aktualisiert die zuletzt verfügbare Karte. |
| `SearchPlanner._on_detections(msg)` | Validiert JSON, Map-Punkt und Belegungszelle; dedupliziert und publiziert Fund und Kandidatenziel. |
| `SearchPlanner._read_map_point(detection)` | Liest endliche `x/y/z`-Koordinaten aus einer Erkennung. |
| `SearchPlanner._is_free(x, y)` | Wandelt Weltkoordinaten unter Berücksichtigung der Kartenursprungsrotation in eine Grid-Zelle um und prüft deren Belegung. |
| `SearchPlanner._is_duplicate(color, point)` | Prüft, ob dieselbe Farbe bereits innerhalb des Duplikatradius gespeichert ist. |
| `SearchPlanner._publish_marker(color, point)` | Publiziert eine persistente RViz-Kugel auf `/search/markers`. |
| `SearchPlanner._publish_candidate_pose(point)` | Publiziert den Punkt auf `/search/next_goal`; löst keine Fahrt aus. |
| `map_msg` | Letzte `OccupancyGrid`-Nachricht. |
| `found` | Bereits angenommene Farb-/Positionspaare. |
| `free_max` | Belegungswerte ab diesem Grenzwert gelten nicht als frei. |
| `duplicate_radius_m` | Abstand, unter dem ein Treffer derselben Farbe als Duplikat gilt. |

### `search_coordinator.py`

| Name | Bedeutung |
|---|---|
| `SearchCoordinator._on_detections(msg)` | Validiert JSON und sammelt neue Erkennungen. |
| `SearchCoordinator._on_candidate(msg)` | Zählt map-frame-Kandidatenziele und aktualisiert den Status. |
| `SearchCoordinator._validated_detection(item)` | Prüft Farbe und endliche Kartenkoordinaten einer Erkennung. |
| `SearchCoordinator._already_seen(detection)` | Verwirft bereits gespeicherte Treffer anhand Farbe und Distanz. |
| `SearchCoordinator._publish_status(state)` | Publiziert Zustandsname, eindeutige Treffer und Kandidatenzahl als JSON. |
| `detections` | Eindeutige erkannte Farbpositionen. |
| `candidate_count` | Anzahl der vom Planner gelieferten Kandidatenziele. |
| `latest_candidate` | Letzte bestätigte Kandidatenposition. |

### Launch-Datei

`launch/search_launch.py` startet alle drei Nodes gemeinsam und erlaubt,
Bild-, Kamera-Info-, Karten-Topic und Kartenrahmen über Launch-Argumente zu
überschreiben.

## Bauen und Starten

Im ROS-2-Workspace, der dieses Repository enthält:

```bash
cd ~/turtlebot3_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select turtlebot3_search
source install/setup.bash
```

Vor dem Start müssen auf dem Remote-PC die Umgebungsvariablen passend zum
TurtleBot gesetzt sein. Im vorhandenen Repository ist dafür beispielsweise
`remote-env.sh` dokumentiert. Dann:

```bash
ros2 launch turtlebot3_search search_launch.py
```

Bei abweichenden Kameratopics:

```bash
ros2 launch turtlebot3_search search_launch.py \
  image_topic:=/camera/image_raw \
  camera_info_topic:=/camera/camera_info \
  map_topic:=/map \
  map_frame:=map
```

Die Standardparameter suchen nach Grün. Für einen anderen Farbbereich kann der
Detector direkt gestartet und mit HSV-Grenzen konfiguriert werden:

```bash
ros2 run turtlebot3_search visual_detector --ros-args \
  -p color_label:=green \
  -p hsv_lower:="[35,60,40]" \
  -p hsv_upper:="[85,255,255]"
```

HSV-Werte und `min_area_px` müssen vor dem Versuch an die Beleuchtung, Kamera und
Größe der Felder angepasst werden. In diesem ersten Stand wird je
Detector-Instanz ein HSV-Bereich ausgewertet.

## Testanleitung

1. **Topics prüfen** – Kamera, Kalibrierung und Karte müssen publiziert werden:

   ```bash
   ros2 topic list
   ros2 topic echo /camera/camera_info --once
   ros2 topic echo /map --once
   ```

2. **TF prüfen** – Der konkrete Kamerarahmen ist aus dem `header.frame_id` der
   Bildnachricht zu entnehmen. Zwischen `map` und diesem Rahmen muss eine
   Transformation verfügbar sein:

   ```bash
   ros2 topic echo /camera/image_raw --once
   ros2 run tf2_ros tf2_echo map camera_color_optical_frame
   ```

   `camera_color_optical_frame` ist durch den tatsächlich verwendeten
   `frame_id` zu ersetzen.

   Der Planner verwendet für `/map` transient-local QoS, passend zu einer
   latched Karte wie der Nav2-Kartenserver-Karte. Falls der Karten-Publisher
   ausschließlich volatile QoS anbietet, muss seine QoS-Konfiguration geprüft
   und die Subscription entsprechend angepasst werden.

3. **Nodes starten** – Such-Launch auf dem Remote-PC ausführen. Für dieses
   Meilenstein-Setup muss der Roboter zunächst stillstehen; er wird von den Nodes
   nicht bewegt.

4. **Farbfeld zeigen** – Ein Testfeld mit ausreichender Größe ins Kamerabild
   bringen. Die Ausgabe des Detectors sollte Treffer melden; die Projektions-
   und TF-Voraussetzungen müssen erfüllt sein.

5. **Nachrichten prüfen**:

   ```bash
   ros2 topic echo /search/detections
   ros2 topic echo /search/next_goal
   ros2 topic echo /search/status
   ```

6. **Karte in RViz prüfen** – RViz mit `map` als Fixed Frame öffnen und ein
   `MarkerArray`-Display auf `/search/markers` hinzufügen. Den Marker mit der
   bekannten Position des Testfelds vergleichen. Nur wenn die Position
   plausibel ist, sollte Navigation später an diesen Daten angeschlossen werden.

Wenn keine Treffer erscheinen, zuerst Topics und `CameraInfo`, anschließend
HSV-Bereich und Mindestfläche prüfen. Wenn Erkennungen nicht in der Karte
auftauchen, TF-Verfügbarkeit, Bild-`frame_id`, Kartenbelegung und die
Bodenebenenannahme kontrollieren.

## Zusammenspiel und nächster Ausbau

- **Kamera-Node:** liefert `Image` und `CameraInfo`. Die vorhandenen Befehle in
  `Commands.md` zeigen einen Start für `camera_ros`; die Topics und der
  Kamerarahmen können je nach Startargumenten abweichen.
- **TF/Robot-Description:** muss den optischen Kamerarahmen korrekt relativ zum
  Roboter veröffentlichen; Nav2/AMCL muss `map` mit dem Roboter verbinden.
- **Karte/Nav2:** `/map` wird zur Plausibilitätsprüfung verwendet. Die
  Kandidatenpose wird noch nicht an `/navigate_to_pose` weitergeleitet.
- **RViz:** zeigt die akzeptierten Feldpositionen im Kartenrahmen.

Als nächster Ausbau können Text/OCR-Erkennung und eine robuste Objekt-ID ergänzt
werden. Danach kann ein eigenständiger Abdeckungsplaner freie Kartenflächen
systematisch abfahren und Nav2-Ziele senden. Für eine sichere Integration sollte
die Navigation zunächst hinter einem expliziten Start-/Freigabezustand des
Coordinators bleiben.
