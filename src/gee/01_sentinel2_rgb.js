var START = '2026-09-01';
var END = '2026-12-15';
var CLEAR_THRESHOLD = 0.6;
var EXPORT_FOLDER = 'korkuteli-data';
var EXPORT_CRS = 'EPSG:5254';
var VIS = {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000, gamma: 1.2};

var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
  .filter(ee.Filter.eq('ADM2_NAME', 'Korkuteli'));
var bbox = ee.Geometry.Rectangle([29.7467, 36.7529, 30.5094, 37.3936]);
var studyArea = ee.FeatureCollection(ee.Algorithms.If(
  gaul.size().gt(0), gaul, ee.FeatureCollection([ee.Feature(bbox)])));
var aoi = studyArea.geometry();

var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate(START, END)
  .linkCollection(csPlus, ['cs_cdf'])
  .map(function (img) {
    return img.set('day', img.date().format('YYYY-MM-dd'));
  });

var days = ee.List(s2.aggregate_array('day')).distinct();
var candidates = ee.FeatureCollection(days.map(function (day) {
  var sameDay = s2.filter(ee.Filter.eq('day', day));
  var clear = sameDay.mosaic().select('cs_cdf').gte(CLEAR_THRESHOLD).unmask(0);
  var clearFraction = clear.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: aoi,
    scale: 200,
    maxPixels: 1e9
  }).get('cs_cdf');
  return ee.Feature(null, {day: day, clear_fraction: clearFraction, tiles: sameDay.size()});
})).sort('clear_fraction', false);

var best = ee.Feature(candidates.first());
var bestDay = ee.String(best.get('day'));
var scene = s2.filter(ee.Filter.eq('day', bestDay));
var rgb = scene.mosaic().select(['B4', 'B3', 'B2']).clip(aoi);

var metadata = ee.FeatureCollection([best.set({
  boundary_source: ee.Algorithms.If(gaul.size().gt(0), 'FAO/GAUL/2015/level2', 'OSM bounding box'),
  collection: 'COPERNICUS/S2_SR_HARMONIZED',
  cloud_mask: 'GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED cs_cdf >= ' + CLEAR_THRESHOLD,
  search_window: START + ' / ' + END,
  products: scene.aggregate_array('PRODUCT_ID').join(';'),
  spacecraft: scene.aggregate_array('SPACECRAFT_NAME').distinct().join(';'),
  scene_cloud_pct: scene.aggregate_mean('CLOUDY_PIXEL_PERCENTAGE'),
  bands: 'B4 B3 B2 (10 m)',
  export_crs: EXPORT_CRS
})]);

print('Candidate dates (best first)', candidates.limit(10));
print('Selected scene', metadata);

Map.centerObject(aoi, 10);
Map.setOptions('HYBRID');
Map.addLayer(rgb, VIS, 'Sentinel-2 RGB');
Map.addLayer(ee.Image().byte().paint(studyArea, 0, 2), {palette: ['ffff00']}, 'Korkuteli boundary');

var titleLabel = ui.Label('Korkuteli, Antalya - Sentinel-2 L2A true colour (B4, B3, B2)',
  {fontWeight: 'bold', fontSize: '15px', margin: '2px 6px'});
var dateLabel = ui.Label('Image date: ...', {fontSize: '14px', margin: '2px 6px'});
Map.add(ui.Panel([titleLabel, dateLabel], ui.Panel.Layout.flow('vertical'),
  {position: 'top-center', padding: '6px'}));

bestDay.evaluate(function (day) {
  dateLabel.setValue('Image date: ' + day + '  |  Copernicus Sentinel-2 / ESA');
  var name = 'korkuteli_s2_rgb_' + day.replace(/-/g, '');
  Export.image.toDrive({
    image: rgb.visualize(VIS),
    description: name,
    folder: EXPORT_FOLDER,
    fileNamePrefix: name,
    region: aoi,
    scale: 10,
    crs: EXPORT_CRS,
    maxPixels: 1e10
  });
  Export.table.toDrive({
    collection: metadata,
    description: name + '_metadata',
    folder: EXPORT_FOLDER,
    fileNamePrefix: name + '_metadata',
    fileFormat: 'CSV'
  });
});
