var EXPORT_FOLDER = 'korkuteli-data';
var EXPORT_CRS = 'EPSG:5254';
var NODATA = -32768;
var S2_START = '2026-05-01';
var S2_END = '2026-10-31';
var VIIRS_START = '2025-11-01';
var VIIRS_END = '2026-11-01';
var CLEAR_THRESHOLD = 0.6;

var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
  .filter(ee.Filter.eq('ADM2_NAME', 'Korkuteli'));
var bbox = ee.Geometry.Rectangle([29.7467, 36.7529, 30.5094, 37.3936]);
var studyArea = ee.FeatureCollection(ee.Algorithms.If(
  gaul.size().gt(0), gaul, ee.FeatureCollection([ee.Feature(bbox)])));
var aoi = studyArea.geometry();
var region = aoi.buffer(3000).bounds();

function at(img, scale) {
  return img.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject({crs: EXPORT_CRS, scale: scale});
}

var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region)
  .filterDate(S2_START, S2_END)
  .linkCollection(csPlus, ['cs_cdf'])
  .map(function (img) {
    return img.updateMask(img.select('cs_cdf').gte(CLEAR_THRESHOLD))
      .select(['B3', 'B4', 'B8', 'B11']).divide(10000);
  })
  .median()
  .setDefaultProjection({crs: EXPORT_CRS, scale: 10});
var ndvi = s2.normalizedDifference(['B8', 'B4']);
var ndbi = s2.normalizedDifference(['B11', 'B8']);
var mndwi = s2.normalizedDifference(['B3', 'B11']);

var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(VIIRS_START, VIIRS_END)
  .select('avg_rad')
  .median();

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region);
var dem = demCol.select('DEM').mosaic()
  .setDefaultProjection(demCol.first().select('DEM').projection());
var slope = ee.Terrain.slope(dem);

var worldCover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var builtShare = worldCover.eq(50).multiply(100);

var ghsl = ee.ImageCollection('JRC/GHSL/P2023A/GHS_BUILT_S');
var built2010 = ghsl.filterDate('2010-01-01', '2011-01-01').first().select('built_surface');
var built2020 = ghsl.filterDate('2020-01-01', '2021-01-01').first().select('built_surface');
var builtChange = built2020.subtract(built2010);

var layers = [
  {name: 'ndvi', img: at(ndvi, 30).multiply(10000), scale: 30,
   source: 'COPERNICUS/S2_SR_HARMONIZED median ' + S2_START + '/' + S2_END + ', (B8-B4)/(B8+B4) x 10000'},
  {name: 'ndbi', img: at(ndbi, 30).multiply(10000), scale: 30,
   source: 'COPERNICUS/S2_SR_HARMONIZED median ' + S2_START + '/' + S2_END + ', (B11-B8)/(B11+B8) x 10000'},
  {name: 'mndwi', img: at(mndwi, 30).multiply(10000), scale: 30,
   source: 'COPERNICUS/S2_SR_HARMONIZED median ' + S2_START + '/' + S2_END + ', (B3-B11)/(B3+B11) x 10000'},
  {name: 'viirs', img: viirs.multiply(100).reproject({crs: EXPORT_CRS, scale: 450}), scale: 450,
   source: 'NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG avg_rad median ' + VIIRS_START + '/' + VIIRS_END + ', nW/cm2/sr x 100'},
  {name: 'elevation', img: at(dem, 30), scale: 30,
   source: 'COPERNICUS/DEM/GLO30 DEM, m'},
  {name: 'slope', img: at(slope, 30).multiply(100), scale: 30,
   source: 'COPERNICUS/DEM/GLO30 ee.Terrain.slope, degrees x 100'},
  {name: 'built_share', img: at(builtShare, 30), scale: 30,
   source: 'ESA/WorldCover/v200 (2021) class 50 share in 30 m cell, %'},
  {name: 'landcover', img: worldCover.reduceResolution({reducer: ee.Reducer.mode(), maxPixels: 1024})
     .reproject({crs: EXPORT_CRS, scale: 30}), scale: 30,
   source: 'ESA/WorldCover/v200 (2021) class, mode in 30 m cell'},
  {name: 'built_change', img: builtChange.reproject({crs: EXPORT_CRS, scale: 100}), scale: 100,
   source: 'JRC/GHSL/P2023A/GHS_BUILT_S built_surface 2020 minus 2010, m2 per 100 m cell'}
];

var meta = ee.FeatureCollection(layers.map(function (l) {
  return ee.Feature(null, {
    layer: l.name,
    file: 'korkuteli_' + l.name + '.tif',
    source: l.source,
    resolution_m: l.scale,
    crs: EXPORT_CRS,
    nodata: NODATA,
    data_type: 'int16'
  });
}));

layers.forEach(function (l) {
  Export.image.toDrive({
    image: l.img.round().toInt16().unmask(NODATA).clip(region),
    description: 'korkuteli_' + l.name,
    folder: EXPORT_FOLDER,
    fileNamePrefix: 'korkuteli_' + l.name,
    region: region,
    scale: l.scale,
    crs: EXPORT_CRS,
    maxPixels: 1e10,
    formatOptions: {cloudOptimized: true, noData: NODATA}
  });
});

Export.table.toDrive({
  collection: meta,
  description: 'korkuteli_feature_rasters_metadata',
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'korkuteli_feature_rasters_metadata',
  fileFormat: 'CSV'
});

Export.table.toDrive({
  collection: studyArea,
  description: 'korkuteli_boundary_gaul',
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'korkuteli_boundary_gaul',
  fileFormat: 'GeoJSON'
});

Map.centerObject(aoi, 10);
Map.addLayer(ndvi.clip(aoi), {min: 0, max: 0.8, palette: ['white', 'green']}, 'NDVI', false);
Map.addLayer(dem.clip(aoi), {min: 900, max: 2200}, 'Elevation', false);
Map.addLayer(viirs.clip(aoi), {min: 0, max: 20}, 'VIIRS', false);
Map.addLayer(builtShare.clip(aoi), {min: 0, max: 100, palette: ['black', 'red']}, 'Built-up', false);
Map.addLayer(ee.Image().byte().paint(studyArea, 0, 2), {palette: ['ffff00']}, 'Korkuteli boundary');
print('Feature rasters', meta);
