# Attribute Description Table

Descriptions are INFERRED. Types and values reuse TASK-01 whole-file evidence. Full cardinalities above the TASK-01 cap remain NOT_MEASURED.

| attribute_name | description_en | description_tr | measurement_unit | model_role | evidence_status |
| --- | --- | --- | --- | --- | --- |
| ID | Record identifier | Kayıt kimliği | code | IDENTIFIER | INFERRED |
| Source | Traffic data provider label | Trafik verisi sağlayıcı etiketi | category | METADATA | INFERRED |
| Severity | Reported traffic impact level (1–4) | Bildirilen trafik etki düzeyi (1–4) | ordinal label | TARGET | INFERRED |
| Start_Time | Recorded accident start time | Kaydedilen kaza başlangıç zamanı | local timestamp | REVIEW_REQUIRED | INFERRED |
| End_Time | Recorded accident end time | Kaydedilen kaza bitiş zamanı | local timestamp | POTENTIAL_LEAKAGE | INFERRED |
| Start_Lat | Latitude of the accident start point | Kaza başlangıç noktasının enlemi | degrees | CANDIDATE | INFERRED |
| Start_Lng | Longitude of the accident start point | Kaza başlangıç noktasının boylamı | degrees | CANDIDATE | INFERRED |
| End_Lat | Latitude of the reported end point | Bildirilen bitiş noktasının enlemi | degrees | POTENTIAL_LEAKAGE | INFERRED |
| End_Lng | Longitude of the reported end point | Bildirilen bitiş noktasının boylamı | degrees | POTENTIAL_LEAKAGE | INFERRED |
| Distance(mi) | Reported length of affected road | Etkilendiği bildirilen yol uzunluğu | miles | POTENTIAL_LEAKAGE | INFERRED |
| Description | Text describing the reported traffic incident | Bildirilen trafik olayının metin açıklaması | text | POTENTIAL_LEAKAGE | INFERRED |
| Street | Street name associated with the location | Konumla ilişkili sokak veya yol adı | category | REVIEW_REQUIRED | INFERRED |
| City | City associated with the location | Konumla ilişkili şehir | category | REVIEW_REQUIRED | INFERRED |
| County | County associated with the location | Konumla ilişkili ilçe | category | REVIEW_REQUIRED | INFERRED |
| State | US state code associated with the location | Konumla ilişkili ABD eyalet kodu | code | CANDIDATE | INFERRED |
| Zipcode | Postal code associated with the location | Konumla ilişkili posta kodu | code | REVIEW_REQUIRED | INFERRED |
| Country | Country code associated with the location | Konumla ilişkili ülke kodu | code | REVIEW_REQUIRED | INFERRED |
| Timezone | Time zone label for the recorded location | Kaydedilen konumun zaman dilimi etiketi | category | CANDIDATE | INFERRED |
| Airport_Code | Airport or station code linked to weather data | Hava verisiyle ilişkili havaalanı veya istasyon kodu | code | REVIEW_REQUIRED | INFERRED |
| Weather_Timestamp | Timestamp associated with the weather observation | Hava gözlemiyle ilişkili zaman damgası | timestamp | METADATA | INFERRED |
| Temperature(F) | Recorded air temperature | Kaydedilen hava sıcaklığı | degrees Fahrenheit | CANDIDATE | INFERRED |
| Wind_Chill(F) | Recorded wind chill temperature | Kaydedilen rüzgâr etkili hissedilen sıcaklık | degrees Fahrenheit | CANDIDATE | INFERRED |
| Humidity(%) | Recorded relative humidity | Kaydedilen bağıl nem | percent | CANDIDATE | INFERRED |
| Pressure(in) | Recorded atmospheric pressure | Kaydedilen atmosfer basıncı | inches of mercury | CANDIDATE | INFERRED |
| Visibility(mi) | Recorded visibility distance | Kaydedilen görüş mesafesi | miles | CANDIDATE | INFERRED |
| Wind_Direction | Recorded wind direction category | Kaydedilen rüzgâr yönü kategorisi | category | CANDIDATE | INFERRED |
| Wind_Speed(mph) | Recorded wind speed | Kaydedilen rüzgâr hızı | miles per hour | CANDIDATE | INFERRED |
| Precipitation(in) | Recorded precipitation amount | Kaydedilen yağış miktarı | inches | CANDIDATE | INFERRED |
| Weather_Condition | Recorded weather condition category | Kaydedilen hava durumu kategorisi | category | CANDIDATE | INFERRED |
| Amenity | Indicator of a nearby amenity | Yakındaki hizmet veya olanak noktası göstergesi | boolean | CANDIDATE | INFERRED |
| Bump | Indicator of a nearby road bump | Yakındaki yol kasisi göstergesi | boolean | CANDIDATE | INFERRED |
| Crossing | Indicator of a nearby crossing | Yakındaki geçit göstergesi | boolean | CANDIDATE | INFERRED |
| Give_Way | Indicator of a nearby yield sign | Yakındaki yol ver işareti göstergesi | boolean | CANDIDATE | INFERRED |
| Junction | Indicator of a nearby junction | Yakındaki yol birleşimi göstergesi | boolean | CANDIDATE | INFERRED |
| No_Exit | Indicator of a nearby no-exit road | Yakındaki çıkmaz yol göstergesi | boolean | CANDIDATE | INFERRED |
| Railway | Indicator of a nearby railway feature | Yakındaki demiryolu unsuru göstergesi | boolean | CANDIDATE | INFERRED |
| Roundabout | Indicator of a nearby roundabout | Yakındaki dönel kavşak göstergesi | boolean | CANDIDATE | INFERRED |
| Station | Indicator of a nearby transport station | Yakındaki ulaşım istasyonu göstergesi | boolean | CANDIDATE | INFERRED |
| Stop | Indicator of a nearby stop sign | Yakındaki dur işareti göstergesi | boolean | CANDIDATE | INFERRED |
| Traffic_Calming | Indicator of a nearby traffic-calming feature | Yakındaki trafik yatıştırma unsuru göstergesi | boolean | CANDIDATE | INFERRED |
| Traffic_Signal | Indicator of a nearby traffic signal | Yakındaki trafik ışığı göstergesi | boolean | CANDIDATE | INFERRED |
| Turning_Loop | Indicator of a nearby turning loop | Yakındaki dönüş halkası göstergesi | boolean | REVIEW_REQUIRED | INFERRED |
| Sunrise_Sunset | Day or night label using sunrise and sunset | Gün doğumu ve batımına göre gündüz/gece etiketi | category | CANDIDATE | INFERRED |
| Civil_Twilight | Day or night label using civil twilight | Sivil alacakaranlığa göre gündüz/gece etiketi | category | CANDIDATE | INFERRED |
| Nautical_Twilight | Day or night label using nautical twilight | Denizcilik alacakaranlığına göre gündüz/gece etiketi | category | CANDIDATE | INFERRED |
| Astronomical_Twilight | Day or night label using astronomical twilight | Astronomik alacakaranlığa göre gündüz/gece etiketi | category | CANDIDATE | INFERRED |
