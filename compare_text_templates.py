"""GeoMSNet 三组文本模板对照表

每个类别下依次列出类别名称、普通视觉描述和地学引导描述，分别为 1、8、8 句。
前两组来自 text_ablation_20261225/prompts.json，第三组来自 GeoMSNet.py 的
PMSC_MULTI_TEMPLATES。保留原始英文、标点和顺序，包括三组共有的首句。

数据集键与模型一致。类别编号从 1 开始，与数据集标签一致。
在 Python 中可用 TEMPLATES["Houston"]["Healthy grass"]["Visual Descriptions"]。
直接运行显示全部类别，也可指定数据集或类别，例如

    python compare_text_templates.py Houston2013 1
    python compare_text_templates.py MUUFL
    python compare_text_templates.py Trento 5
"""

TEMPLATES = {
    # ==================================================================
    # Houston2013 · 15 个类别
    # ==================================================================
    "Houston": {
        # Houston2013 · 01 · Healthy grass  (model index 0)
        "Healthy grass": {
            "Class Name Only": [
                "This is healthy grass area.",
            ],
            "Visual Descriptions": [
                "This is healthy grass area.",
                "In this image, the grass forms a continuous patch of vivid green.",
                "Here, fine blades give the area a soft, even texture.",
                "Overall, the green cover has few visible gaps or bare spots.",
                "In this view, small variations of green blend into a uniform surface.",
                "In the scene, the area looks like a dense carpet of grass.",
                "The grass has a bright green appearance from above.",
                "Across the image, subtle streaks of lighter green cross the grassy patch.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is healthy grass area.",
                "This is a region covered by dense and vigorously green grass.",
                "This area shows high near-infrared reflectance typical of healthy vegetation.",
                "This region is composed of lush, well-watered natural turf.",
                "This area is located on flat open ground with uniform green coverage.",
                "This is a well-maintained lawn with strong photosynthetic activity.",
                "This region exhibits rich green color in summer growing season.",
                "This is an area of thriving grass with high NDVI value.",
            ],
        },

        # Houston2013 · 02 · Stressed grass  (model index 1)
        "Stressed grass": {
            "Class Name Only": [
                "This is stressed grass area.",
            ],
            "Visual Descriptions": [
                "This is stressed grass area.",
                "In this view, the grass looks pale green with scattered yellow patches.",
                "Brown flecks interrupt the green color of the grass.",
                "In this image, the grass cover looks thin in several places.",
                "The grassy surface has a mottled yellow-green appearance.",
                "Here, small gaps break up the fine texture of the grass.",
                "From above, the area shows irregular patches of dull tan grass.",
                "Overall, green and straw-colored patches have softly blended edges.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is stressed grass area.",
                "This region shows yellowing or browning grass under environmental stress.",
                "This area exhibits reduced near-infrared reflectance due to vegetation stress.",
                "This region contains dehydrated or heat-damaged turf.",
                "This is a dry lawn area often near pavement or under direct sun exposure.",
                "This area has deteriorating grass with reduced chlorophyll content.",
                "This region shows dormant or wilting grass during dry season.",
                "This is a distressed turf area with low vegetation vitality.",
            ],
        },

        # Houston2013 · 03 · Synthetic grass  (model index 2)
        "Synthetic grass": {
            "Class Name Only": [
                "This is synthetic grass area.",
            ],
            "Visual Descriptions": [
                "This is synthetic grass area.",
                "In this image, this grassy area has an unusually even green color.",
                "In this view, the surface shows a fine and highly regular texture.",
                "From above, large stretches of green look nearly identical in tone.",
                "Here, the green patch often has sharply defined straight edges.",
                "The grass forms a smooth field of saturated green.",
                "In the aerial view, few visible color variations interrupt the green surface.",
                "A uniform green pattern extends across the entire patch.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is synthetic grass area.",
                "This region is covered by artificial turf with uniform greenish texture.",
                "This area shows flat and homogeneous spectral response unlike natural vegetation.",
                "This region is composed of man-made plastic or rubber grass fibers.",
                "This is a sports field or playground surface made of artificial turf.",
                "This area serves as a recreational ground with fake grass installation.",
                "This region maintains the same appearance regardless of season.",
                "This is an artificial lawn surface used for athletic facilities.",
            ],
        },

        # Houston2013 · 04 · Trees  (model index 3)
        "Trees": {
            "Class Name Only": [
                "This is trees area.",
            ],
            "Visual Descriptions": [
                "This is trees area.",
                "In this image, rounded green crowns form irregular clusters across the area.",
                "In this view, the tree cover shows a coarse and uneven texture.",
                "In the aerial view, small dark gaps separate the leafy green crowns.",
                "Overall, the tree outlines look irregular when seen from above.",
                "In the scene, light and dark green patches overlap in the canopy.",
                "From above, groups of rounded crowns form a scalloped outer edge.",
                "Here, individual trees appear as distinct clumps of green foliage.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is trees area.",
                "This region is densely covered by tall trees with rich green canopies.",
                "This area exhibits high near-infrared return and textured canopy surface.",
                "This region is composed of woody plants with broad or needle-like leaves.",
                "This is a forested or tree-lined area near roads or parks.",
                "This area provides shade and acts as urban green infrastructure.",
                "This region shows seasonal leaf changes from green to red in autumn.",
                "This is a wooded area with multiple overlapping tree crowns.",
            ],
        },

        # Houston2013 · 05 · Soil  (model index 4)
        "Soil": {
            "Class Name Only": [
                "This is soil area.",
            ],
            "Visual Descriptions": [
                "This is soil area.",
                "In this image, the exposed surface has a light brown appearance.",
                "Fine grains give the brown area a speckled texture.",
                "In this view, the area contains irregular patches of tan and brown.",
                "Here, darker flecks appear against a pale earthy background.",
                "In the scene, the bare patch has a rough and uneven outline.",
                "Across the image, small streaks of beige cross the exposed brown surface.",
                "From above, the area shows a muted pattern of earthy colors.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is soil area.",
                "This region shows exposed bare earth with brownish or reddish color.",
                "This area exhibits low visible reflectance and moderate infrared response.",
                "This region is composed of mineral sediments, clay, or sandy ground.",
                "This is a construction site, farm plot, or bare land without vegetation.",
                "This area has no vegetation cover and shows raw ground surface.",
                "This region may appear darker after rainfall due to moisture absorption.",
                "This is a bare soil patch exposed to erosion or human activity.",
            ],
        },

        # Houston2013 · 06 · Water  (model index 5)
        "Water": {
            "Class Name Only": [
                "This is water area.",
            ],
            "Visual Descriptions": [
                "This is water area.",
                "In the aerial view, the surface appears as a smooth dark blue patch.",
                "From above, the water has very little visible detail across its interior.",
                "Here, subtle ripples form fine lines on the dark surface.",
                "A continuous blue-green area has a distinct outer boundary.",
                "Small bright glints appear across the otherwise smooth water.",
                "In this image, the water shows broad areas of nearly uniform color.",
                "Overall, the edges of the dark water trace a continuous contour.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is water area.",
                "This region is covered by standing or flowing water with dark blue appearance.",
                "This area shows very low reflectance across all spectral bands.",
                "This region consists of liquid water such as a pond, lake, or channel.",
                "This is an urban water body surrounded by roads or green spaces.",
                "This area serves as a drainage basin or recreational water feature.",
                "This region appears consistently dark in both visible and infrared imagery.",
                "This is a surface water body with smooth and uniform spectral signature.",
            ],
        },

        # Houston2013 · 07 · Residential  (model index 6)
        "Residential": {
            "Class Name Only": [
                "This is residential area.",
            ],
            "Visual Descriptions": [
                "This is residential area.",
                "In this image, small rectangular roofs form repeated clusters across the area.",
                "In this view, narrow gaps separate rows of differently colored rooftops.",
                "From above, green patches alternate with groups of small angular roofs.",
                "Here, the area shows a fine mosaic of compact shapes.",
                "Short straight lines divide blocks of small rooftops.",
                "In the aerial view, individual roof outlines vary in size and orientation.",
                "Small light and dark rectangles create a patchwork pattern.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is residential area.",
                "This region contains houses, apartment buildings, and private yards.",
                "This area shows mixed spectral response from rooftops, lawns, and driveways.",
                "This region is composed of low-rise to mid-rise residential buildings.",
                "This is a suburban neighborhood with regular block patterns.",
                "This area is used for private housing and domestic living.",
                "This region includes gardens, fences, and private green spaces.",
                "This is a housing district with dense but varied built structures.",
            ],
        },

        # Houston2013 · 08 · Commercial  (model index 7)
        "Commercial": {
            "Class Name Only": [
                "This is commercial area.",
            ],
            "Visual Descriptions": [
                "This is commercial area.",
                "Broad rectangular roofs dominate the view from above.",
                "In the aerial view, large pale shapes appear beside open gray areas.",
                "Within the visible area, long straight roof edges meet at distinct corners.",
                "In this image, several large blocks form a coarse geometric pattern.",
                "In this view, the roof surfaces show broad areas of uniform color.",
                "Small dark rectangles interrupt the larger light roof shapes.",
                "In the scene, the area contains large angular shapes with wide gaps.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is commercial area.",
                "This region contains large retail buildings, shopping centers, or offices.",
                "This area shows flat rooftops with HVAC units and strong reflectance.",
                "This region is composed of large-footprint commercial structures.",
                "This is a business district with parking lots and wide access roads.",
                "This area serves retail trade, finance, or service industries.",
                "This region has high impervious surface coverage and low vegetation.",
                "This is a commercial zone with warehouses, stores, or corporate buildings.",
            ],
        },

        # Houston2013 · 09 · Road  (model index 8)
        "Road": {
            "Class Name Only": [
                "This is road area.",
            ],
            "Visual Descriptions": [
                "This is road area.",
                "From above, the road appears as a continuous narrow gray strip.",
                "In this image, two roughly parallel edges outline the road surface.",
                "Here, the gray strip bends smoothly across the image.",
                "Small light markings follow the length of the road.",
                "In this view, the road has a relatively even gray texture.",
                "Long strips of similar width meet at visible junctions.",
                "The road forms a thin branching pattern from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is road area.",
                "This region contains paved road surface for local traffic.",
                "This area shows moderate grey reflectance typical of asphalt or concrete.",
                "This region is composed of paved asphalt or concrete for vehicles.",
                "This is a local street or urban road with lane markings.",
                "This area supports vehicular and pedestrian movement in the city.",
                "This region shows linear patterns with low vegetation on the sides.",
                "This is a paved road surface used for everyday transportation.",
            ],
        },

        # Houston2013 · 10 · Highway  (model index 9)
        "Highway": {
            "Class Name Only": [
                "This is highway area.",
            ],
            "Visual Descriptions": [
                "This is highway area.",
                "In this image, a wide gray band contains several parallel lanes.",
                "Here, long dashed white lines divide the broad road surface.",
                "In this view, two wide strips often run alongside each other.",
                "In the scene, the highway curves gradually while keeping a similar width.",
                "Across the image, a narrow central strip separates two groups of lanes.",
                "In the image, the surface has a smooth texture with repeated lines.",
                "From above, several long bright stripes follow the same sweeping curve.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is highway area.",
                "This region contains wide multi-lane roads with smooth asphalt surface.",
                "This area shows broad linear features with high reflectance at speed.",
                "This region is composed of wide paved expressway with lane dividers.",
                "This is a major arterial road connecting different urban areas.",
                "This area is designed for high-speed long-distance vehicle travel.",
                "This region has elevated or ground-level highway with ramps and bridges.",
                "This is a freeway or expressway with multiple lanes and no traffic lights.",
            ],
        },

        # Houston2013 · 11 · Railway  (model index 10)
        "Railway": {
            "Class Name Only": [
                "This is railway area.",
            ],
            "Visual Descriptions": [
                "This is railway area.",
                "In this image, two fine parallel lines trace a long narrow strip.",
                "In this view, short crosswise marks repeat along the railway tracks.",
                "Here, the track edges remain closely spaced through gentle curves.",
                "A narrow band of coarse gray texture surrounds the lines.",
                "The railway appears as a pair of thin dark strokes.",
                "In the scene, multiple pairs of lines sometimes run side by side.",
                "From above, a regular striped pattern extends along the narrow track.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is railway area.",
                "This region contains rail tracks with gravel ballast and metal rails.",
                "This area shows narrow linear features with mixed ballast reflectance.",
                "This region is composed of steel rails, sleepers, and gravel bed.",
                "This is a train track corridor running through urban or suburban zones.",
                "This area supports heavy freight or passenger rail transport.",
                "This region has a characteristic double-line pattern with buffer zones.",
                "This is a rail corridor with adjacent overhead power lines or signals.",
            ],
        },

        # Houston2013 · 12 · Parking lot 1  (model index 11)
        "Parking lot 1": {
            "Class Name Only": [
                "This is parking lot area.",
            ],
            "Visual Descriptions": [
                "This is parking lot area.",
                "Pale lines divide a broad gray area into rectangles.",
                "Here, rows of small colored shapes fill parts of the lot.",
                "In this image, the lot has a wide outline with straight edges.",
                "From above, repeated short stripes appear in neatly aligned rows.",
                "In the aerial view, long clear gaps separate groups of marked spaces.",
                "Overall, the gray background contrasts with the bright painted lines.",
                "Small rectangular shapes form a regular grid from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is parking lot area.",
                "This region shows a flat paved surface with regular vehicle markings.",
                "This area exhibits high reflectance from light-colored asphalt or concrete.",
                "This region is composed of an open-air impervious parking surface.",
                "This is a large surface parking lot adjacent to commercial buildings.",
                "This area is used to park private and commercial motor vehicles.",
                "This region has regular grid pattern with parking space dividers.",
                "This is an open parking facility with few trees or vegetation.",
            ],
        },

        # Houston2013 · 13 · Parking lot 2  (model index 12)
        "Parking lot 2": {
            "Class Name Only": [
                "This is another type of parking lot area.",
            ],
            "Visual Descriptions": [
                "This is another type of parking lot area.",
                "Here, the lot appears as an open patch of gray.",
                "Overall, faint markings divide parts of the smooth gray surface.",
                "In this image, large spaces separate small groups of rectangular shapes.",
                "The area shows broad stretches of uninterrupted gray color.",
                "Thin lines form a sparse pattern across the lot.",
                "In this view, a distinct angular outline surrounds the open surface.",
                "A few bright rectangles interrupt the plain gray background.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is another type of parking lot area.",
                "This region contains a paved parking area with different surface texture.",
                "This area has slightly different spectral response from darker or older pavement.",
                "This region is a secondary parking facility with varied surface material.",
                "This is a parking area with different pavement age or maintenance level.",
                "This area provides vehicle storage with distinct surface characteristics.",
                "This region shows aged or weathered asphalt compared to other lots.",
                "This is a parking surface area with alternative paving material.",
            ],
        },

        # Houston2013 · 14 · Tennis court  (model index 13)
        "Tennis court": {
            "Class Name Only": [
                "This is tennis court area.",
            ],
            "Visual Descriptions": [
                "This is tennis court area.",
                "In this image, a rectangular court has a sharply defined colored surface.",
                "Straight white lines form nested rectangles on the court.",
                "Thin bright stripes cross the colored area at right angles.",
                "A central line divides the court into matching halves.",
                "Here, the court surface has an even and smooth appearance.",
                "Long narrow strips run along both sides of the rectangle.",
                "The markings form a symmetrical pattern when viewed from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is tennis court area.",
                "This region shows a rectangular hard court with distinctive boundary lines.",
                "This area exhibits strong reflectance from bright court surface material.",
                "This region is composed of hard acrylic, clay, or rubberized court surface.",
                "This is an athletic facility designed for tennis sport.",
                "This area has bright colored surface with white service line markings.",
                "This region has a fixed rectangular shape with surrounding fencing.",
                "This is a sports court surface with uniform and smooth texture.",
            ],
        },

        # Houston2013 · 15 · Running track  (model index 14)
        "Running track": {
            "Class Name Only": [
                "This is running track area.",
            ],
            "Visual Descriptions": [
                "This is running track area.",
                "Here, the track forms a broad oval around an open area.",
                "In this image, parallel curved lines separate several narrow running lanes.",
                "In this view, two long straight sections connect the rounded ends.",
                "The track often appears as a reddish band from above.",
                "In the scene, thin pale stripes follow the curved outer boundary.",
                "The lanes form a series of closely spaced loops.",
                "From above, a continuous smooth strip surrounds a contrasting central patch.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is running track area.",
                "This region shows an oval athletic track with reddish rubber surface.",
                "This area exhibits bright and uniform spectral response from track material.",
                "This region is composed of rubberized synthetic surface for athletics.",
                "This is a running track typically surrounding a football or grass field.",
                "This area is used for sprinting, jogging, and athletic competitions.",
                "This region has a distinctive elliptical loop shape viewed from above.",
                "This is an outdoor athletic track with consistent surface material.",
            ],
        },
    },

    # ==================================================================
    # MUUFL · 11 个类别
    # ==================================================================
    "Muufl": {
        # MUUFL · 01 · Trees  (model index 0)
        "Trees": {
            "Class Name Only": [
                "This is trees area.",
            ],
            "Visual Descriptions": [
                "This is trees area.",
                "In this view, rounded green crowns form irregular clusters across the area.",
                "From above, the tree cover shows a coarse and uneven texture.",
                "In this image, small dark gaps separate the leafy green crowns.",
                "The tree outlines look irregular when seen from above.",
                "Here, light and dark green patches overlap in the canopy.",
                "Overall, groups of rounded crowns form a scalloped outer edge.",
                "Individual trees appear as distinct clumps of green foliage.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is trees area.",
                "This region is covered by scattered or clustered trees with green canopies.",
                "This area exhibits moderate to high near-infrared reflectance from tree foliage.",
                "This region contains woody vegetation with distinct crown shadows.",
                "This is a tree-dominated zone often along roadsides or open fields.",
                "This area provides shade and habitat within the campus environment.",
                "This region shows seasonal leaf variation in visible bands.",
                "This is a woodland patch with irregular canopy texture.",
            ],
        },

        # MUUFL · 02 · Mostly grass  (model index 1)
        "Mostly grass": {
            "Class Name Only": [
                "This is mostly grass area.",
            ],
            "Visual Descriptions": [
                "This is mostly grass area.",
                "In the aerial view, green grass covers most of the visible area.",
                "From above, a few light patches interrupt the fine green texture.",
                "In this image, the grassy area has a soft irregular outline.",
                "Here, small gaps appear between stretches of continuous green grass.",
                "Fine green streaks blend into a broad grassy patch.",
                "Most of the surface shows similar shades of green.",
                "The area looks like a green carpet with scattered flecks.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is mostly grass area.",
                "This region is predominantly covered by grassy vegetation with few other plants.",
                "This area shows green reflectance typical of turf but with occasional bare spots.",
                "This region consists of managed or natural grass surfaces.",
                "This is an open lawn or meadow area with uniform low vegetation.",
                "This area is used for recreation or as open space.",
                "This region exhibits moderate photosynthetic activity.",
                "This is a grassy field with high percentage of grass cover.",
            ],
        },

        # MUUFL · 03 · Mixed ground surface  (model index 2)
        "Mixed ground surface": {
            "Class Name Only": [
                "This is mixed ground surface area.",
            ],
            "Visual Descriptions": [
                "This is mixed ground surface area.",
                "In the aerial view, irregular patches of green and brown cover the area.",
                "In this image, fine and coarse textures appear beside each other.",
                "In this view, small bare spots break up the patchy green surface.",
                "From above, the ground has a mottled appearance with uneven boundaries.",
                "Several contrasting colors form a scattered mosaic from above.",
                "Here, short streaks and small clumps alternate across the ground.",
                "In the scene, the surface changes in color over short visible distances.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is mixed ground surface area.",
                "This region contains a combination of grass, soil, gravel, and low vegetation.",
                "This area shows heterogeneous spectral response due to varying materials.",
                "This region is composed of transitional surfaces between vegetated and bare ground.",
                "This is a disturbed or patchy area with no single dominant cover type.",
                "This area may represent construction edges or natural ecotones.",
                "This region has mixed pixel signatures in remote sensing imagery.",
                "This is a ground surface with intermingled natural and exposed elements.",
            ],
        },

        # MUUFL · 04 · Dirt and sand  (model index 3)
        "Dirt and sand": {
            "Class Name Only": [
                "This is dirt and sand area.",
            ],
            "Visual Descriptions": [
                "This is dirt and sand area.",
                "Within the visible area, pale beige and light brown tones cover the ground.",
                "From above, the surface has a fine and slightly grainy texture.",
                "In the aerial view, light sandy patches blend into darker brown areas.",
                "In this image, the exposed ground has an uneven and irregular outline.",
                "Overall, small brown flecks stand out against the light background.",
                "In this view, loose streaks of tan run across the pale surface.",
                "Here, broad areas of bare ground look nearly uniform in color.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is dirt and sand area.",
                "This region shows exposed granular material with light brown to tan color.",
                "This area exhibits high visible reflectance and low near-infrared response.",
                "This region is composed of unpacked soil, sand, or fine sediments.",
                "This is a bare ground area without grass or pavement cover.",
                "This area may be a dirt path, sand pit, or construction stockpile.",
                "This region appears bright in visible bands and dark in shortwave infrared.",
                "This is a sandy or dusty surface with loose texture.",
            ],
        },

        # MUUFL · 05 · Road  (model index 4)
        "Road": {
            "Class Name Only": [
                "This is road area.",
            ],
            "Visual Descriptions": [
                "This is road area.",
                "From above, the road appears as a continuous narrow gray strip.",
                "In the aerial view, two roughly parallel edges outline the road surface.",
                "Here, the gray strip bends smoothly across the image.",
                "Small light markings follow the length of the road.",
                "In this image, the road has a relatively even gray texture.",
                "Long strips of similar width meet at visible junctions.",
                "The road forms a thin branching pattern from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is road area.",
                "This region contains paved surface for vehicle traffic within the campus.",
                "This area shows moderate gray reflectance typical of asphalt or concrete.",
                "This region is composed of paved roadway with lane markings.",
                "This is an internal campus road connecting buildings and parking lots.",
                "This area supports slow-speed vehicular and pedestrian movement.",
                "This region has linear geometry with uniform spectral signature.",
                "This is a paved road surface with occasional curbs and drainage.",
            ],
        },

        # MUUFL · 06 · Water  (model index 5)
        "Water": {
            "Class Name Only": [
                "This is water area.",
            ],
            "Visual Descriptions": [
                "This is water area.",
                "In this image, the surface appears as a smooth dark blue patch.",
                "Here, the water has very little visible detail across its interior.",
                "Overall, subtle ripples form fine lines on the dark surface.",
                "A continuous blue-green area has a distinct outer boundary.",
                "Small bright glints appear across the otherwise smooth water.",
                "In this view, the water shows broad areas of nearly uniform color.",
                "The edges of the dark water trace a continuous contour.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is water area.",
                "This region is covered by small ponds, detention basins, or drainage channels.",
                "This area shows very low reflectance across all spectral bands.",
                "This region consists of standing or slow-moving fresh water.",
                "This is an urban water body surrounded by grass or pavement.",
                "This area appears dark in both visible and infrared imagery.",
                "This region may exhibit sun glint depending on viewing angle.",
                "This is a surface water feature with smooth and uniform spectral response.",
            ],
        },

        # MUUFL · 07 · Buildings shadow  (model index 6)
        "Buildings shadow": {
            "Class Name Only": [
                "This is buildings shadow area.",
            ],
            "Visual Descriptions": [
                "This is buildings shadow area.",
                "In this view, a dark angular patch borders a bright roof outline.",
                "From above, the shadow has sharp straight edges and distinct corners.",
                "Here, dark bands follow one side of several rectangular shapes.",
                "In this image, the shaded area shows very little visible texture.",
                "A deep gray shape contrasts with the lighter surrounding area.",
                "Overall, the shadow partly repeats the outline of the building.",
                "The dark patch has a pronounced boundary along its edge.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is buildings shadow area.",
                "This region is cast in shadow by adjacent buildings or tall structures.",
                "This area exhibits extremely low visible and infrared reflectance.",
                "This region receives no direct sunlight and appears dark in all bands.",
                "This is a shaded zone on ground, road, or grass surfaces.",
                "This area complicates land cover classification due to reduced illumination.",
                "This region has similar spectral characteristics to dark water.",
                "This is a shadowed surface with minimal radiance reaching the sensor.",
            ],
        },

        # MUUFL · 08 · Buildings  (model index 7)
        "Buildings": {
            "Class Name Only": [
                "This is buildings area.",
            ],
            "Visual Descriptions": [
                "This is buildings area.",
                "Building roofs appear as large rectangular shapes from above.",
                "In this image, straight edges meet at sharply defined roof corners.",
                "In this view, small dark details interrupt otherwise even roof surfaces.",
                "The buildings form groups of light and dark polygons.",
                "In the scene, narrow bands of shadow border the bright roof edges.",
                "Several adjoining rectangles form a stepped roof outline.",
                "From above, the area shows repeated angular shapes in different sizes.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is buildings area.",
                "This region contains permanent building structures with flat or pitched roofs.",
                "This area shows high reflectance from roof materials like metal, tile, or membrane.",
                "This region is composed of academic, administrative, or maintenance buildings.",
                "This is an occupied building footprint within the university campus.",
                "This area has sharp edges and rectangular geometry.",
                "This region includes roof vents, HVAC units, and skylights.",
                "This is a built structure with impervious roof surface.",
            ],
        },

        # MUUFL · 09 · Sidewalk  (model index 8)
        "Sidewalk": {
            "Class Name Only": [
                "This is sidewalk area.",
            ],
            "Visual Descriptions": [
                "This is sidewalk area.",
                "From above, a narrow pale strip follows the edge of a road.",
                "In the aerial view, the sidewalk has a smooth light gray appearance.",
                "Here, short transverse lines divide the strip into small sections.",
                "Overall, the pale path runs between closely spaced parallel edges.",
                "In this view, the sidewalk turns sharply around the corners of blocks.",
                "The thin light strip contrasts with the darker road.",
                "In this image, small rectangular sections repeat along the narrow path.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is sidewalk area.",
                "This region contains paved pedestrian walkways made of concrete or brick.",
                "This area exhibits bright reflectance from light-colored hard surface.",
                "This region is composed of narrow linear paths adjacent to roads or buildings.",
                "This is a footpath used for walking and light traffic.",
                "This area is often bordered by grass, curbs, or building walls.",
                "This region has uniform texture and high visible albedo.",
                "This is a paved sidewalk surface with occasional shade from trees.",
            ],
        },

        # MUUFL · 10 · Yellow curb  (model index 9)
        "Yellow curb": {
            "Class Name Only": [
                "This is yellow curb area.",
            ],
            "Visual Descriptions": [
                "This is yellow curb area.",
                "From above, a thin yellow line follows the edge of the road.",
                "The bright yellow strip contrasts sharply with the gray surface.",
                "Here, the curb appears as a narrow band of solid color.",
                "A bright line bends around the corner of the pavement.",
                "In this image, the yellow stripe has a nearly constant visible width.",
                "Overall, short yellow segments trace the outline of a gray area.",
                "The curb has clear edges and a smooth yellow appearance.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is yellow curb area.",
                "This region shows painted yellow curbstones along road edges or parking lots.",
                "This area exhibits strong yellow spectral response in visible bands.",
                "This region consists of concrete curbs coated with yellow traffic paint.",
                "This is a safety marking for no-parking zones or loading areas.",
                "This area has linear pattern and high contrast against asphalt.",
                "This region appears bright in green and red bands due to yellow pigment.",
                "This is a painted curb surface used for traffic regulation.",
            ],
        },

        # MUUFL · 11 · Cloth panels  (model index 10)
        "Cloth panels": {
            "Class Name Only": [
                "This is cloth panels area.",
            ],
            "Visual Descriptions": [
                "This is cloth panels area.",
                "In the aerial view, small colored panels have clear and straight outer edges.",
                "Here, the panels appear as compact rectangles viewed from above.",
                "In this image, a vivid patch stands out against the surrounding ground.",
                "In this view, each panel shows a mostly uniform area of color.",
                "From above, the edges of adjoining panels form distinct straight lines.",
                "In the scene, subtle folds appear as thin streaks across the fabric.",
                "Across the image, several small blocks of contrasting colors appear close together.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is cloth panels area.",
                "This region is covered by fabric panels, tarpaulins, or canvas sheets.",
                "This area shows moderate reflectance with texture from woven material.",
                "This region is composed of synthetic or natural cloth stretched over frames.",
                "This is a temporary cover for construction, equipment, or shade structures.",
                "This area may appear as bright or colored patches in imagery.",
                "This region has a non-rigid, flexible surface unlike roofs or pavement.",
                "This is a textile-based surface with distinct spectral signature from vegetation or concrete.",
            ],
        },
    },

    # ==================================================================
    # Trento · 6 个类别
    # ==================================================================
    "Trento": {
        # Trento · 01 · Apple trees  (model index 0)
        "Apple trees": {
            "Class Name Only": [
                "This is apple trees area.",
            ],
            "Visual Descriptions": [
                "This is apple trees area.",
                "In this view, small rounded green crowns form evenly spaced rows.",
                "In the scene, narrow gaps separate individual tree crowns within each row.",
                "Across the image, the trees form a regular grid of green dots.",
                "In the aerial view, parallel rows of rounded foliage cross the plot.",
                "In this image, each crown has a slightly irregular leafy outline.",
                "In the image, alternating light and dark spots create a repeating pattern.",
                "In context, the green clusters look similar in size from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is apple trees area.",
                "This region contains cultivated apple orchards with evenly spaced tree rows.",
                "This area exhibits green canopy reflectance with regular planting patterns.",
                "This region is composed of fruit-bearing apple trees in agricultural land.",
                "This is a managed orchard with pruned trees and visible inter-row soil or grass.",
                "This area shows seasonal flowering and fruit development.",
                "This region has moderate to high near-infrared response during growing season.",
                "This is a temperate fruit tree plantation typical of the Trento region.",
            ],
        },

        # Trento · 02 · Buildings  (model index 1)
        "Buildings": {
            "Class Name Only": [
                "This is buildings area.",
            ],
            "Visual Descriptions": [
                "This is buildings area.",
                "Building roofs appear as large rectangular shapes from above.",
                "In the aerial view, straight edges meet at sharply defined roof corners.",
                "Within the visible area, small dark details interrupt otherwise even roof surfaces.",
                "From above, the buildings form groups of light and dark polygons.",
                "In this image, narrow bands of shadow border the bright roof edges.",
                "Several adjoining rectangles form a stepped roof outline.",
                "In this view, the area shows repeated angular shapes in different sizes.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is buildings area.",
                "This region contains residential or agricultural buildings with various roof types.",
                "This area shows mixed spectral response from rooftops, walls, and shadows.",
                "This region is composed of low-rise stone, brick, or concrete structures.",
                "This is a built-up area within the Trento landscape.",
                "This area includes farmhouses, barns, or village houses.",
                "This region has impervious surfaces with sharp edges and rectangular footprints.",
                "This is a building cluster surrounded by orchards or vineyards.",
            ],
        },

        # Trento · 03 · Ground  (model index 2)
        "Ground": {
            "Class Name Only": [
                "This is ground area.",
            ],
            "Visual Descriptions": [
                "This is ground area.",
                "In the aerial view, the ground appears as a broad open patch.",
                "In this image patch, small scattered details break up the otherwise smooth surface.",
                "In the overhead view, muted brown and green tones blend across the area.",
                "In this view, the ground shows a fine texture with few distinct shapes.",
                "Within the visible area, the open surface has an irregular outer boundary.",
                "In the scene, slight changes in color form broad patches across the ground.",
                "In this image, the area contains long stretches of similar visible texture.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is ground area.",
                "This region shows bare soil, compacted earth, or unpaved surfaces without vegetation.",
                "This area exhibits moderate brown reflectance typical of mineral soil.",
                "This region is composed of tilled or exposed ground in agricultural zones.",
                "This is a non-vegetated open area such as dirt road or construction patch.",
                "This area may appear brighter when dry and darker when moist.",
                "This region has low near-infrared reflectance compared to green vegetation.",
                "This is a bare ground surface between crops or along field edges.",
            ],
        },

        # Trento · 04 · Woods  (model index 3)
        "Woods": {
            "Class Name Only": [
                "This is woods area.",
            ],
            "Visual Descriptions": [
                "This is woods area.",
                "In this image, dense clusters of green tree crowns fill the area.",
                "The canopy has a coarse and strongly mottled texture.",
                "Rounded crowns overlap with little regular spacing between them.",
                "In this view, small dark gaps appear amid dense patches of foliage.",
                "In the scene, irregular shades of green form a continuous leafy cover.",
                "From above, the wooded patch has a rough and uneven outline.",
                "Different crown sizes create an irregular pattern from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is woods area.",
                "This region is covered by dense natural woodland with mixed tree species.",
                "This area exhibits high near-infrared reflectance from multiple canopy layers.",
                "This region is composed of deciduous or coniferous forest in hilly terrain.",
                "This is a forested area providing ecological buffer and timber resources.",
                "This area shows rough canopy texture and irregular boundaries.",
                "This region has significant shadowing between tree crowns.",
                "This is a woodland patch with natural understory and leaf litter.",
            ],
        },

        # Trento · 05 · Vineyard  (model index 4)
        "Vineyard": {
            "Class Name Only": [
                "This is vineyard area.",
            ],
            "Visual Descriptions": [
                "This is vineyard area.",
                "In the aerial view, long green rows form a tightly striped pattern.",
                "In this image, narrow light gaps alternate with darker strips of foliage.",
                "In this view, the rows follow a common direction across the plot.",
                "Within the visible area, thin bands of green appear at regular intervals.",
                "Here, the striped area often has a sharply defined rectangular outline.",
                "In the scene, small leafy clusters blend into long continuous green lines.",
                "From above, several parallel stripes end along the same straight boundary.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is vineyard area.",
                "This region contains rows of grapevines trained on trellises or poles.",
                "This area shows linear pattern of vegetation with exposed soil between rows.",
                "This region is composed of Vitis vinifera plants for wine production.",
                "This is a cultivated vineyard on slopes or flat terrain around Trento.",
                "This area exhibits seasonal canopy growth from bare stems to full leaves.",
                "This region has moderate near-infrared response varying with growth stage.",
                "This is a grape-growing agricultural field with distinct row structure.",
            ],
        },

        # Trento · 06 · Roads  (model index 5)
        "Roads": {
            "Class Name Only": [
                "This is roads area.",
            ],
            "Visual Descriptions": [
                "This is roads area.",
                "In the scene, the road appears as a continuous narrow gray strip.",
                "In this image, two roughly parallel edges outline the road surface.",
                "From above, the gray strip bends smoothly across the image.",
                "Here, small light markings follow the length of the road.",
                "In this view, the road has a relatively even gray texture.",
                "Long strips of similar width meet at visible junctions.",
                "The road forms a thin branching pattern from above.",
            ],
            "Geoscience-Guided Descriptions (Ours)": [
                "This is roads area.",
                "This region contains paved or unpaved roadways connecting farms and villages.",
                "This area shows linear gray or brown surfaces with low vegetation.",
                "This region is composed of asphalt, concrete, or gravel roads.",
                "This is a local road network within the Trento study area.",
                "This area supports light traffic and agricultural machinery.",
                "This region has curvilinear geometry with occasional roadside vegetation.",
                "This is a road surface with consistent width and drainage ditches.",
            ],
        },
    },
}


def get_templates(dataset, strategy):
    """按模型类别顺序返回指定组的二维列表，结构与 PMSC_MULTI_TEMPLATES[dataset] 相同。"""
    return [list(group[strategy]) for group in TEMPLATES[dataset].values()]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="对照同一地物类别的三组英文提示词。")
    parser.add_argument("dataset", nargs="?", help="Houston2013、MUUFL 或 Trento")
    parser.add_argument("class_id", nargs="?", type=int, help="类别编号，从 1 开始")
    args = parser.parse_args()
    titles = {"Houston": "Houston2013", "Muufl": "MUUFL", "Trento": "Trento"}
    for key, title in titles.items():
        if args.dataset and args.dataset.lower() not in (key.lower(), title.lower()):
            continue
        classes = TEMPLATES[key]
        if args.class_id is not None and not 1 <= args.class_id <= len(classes):
            parser.error(f"{title} 的类别编号范围为 1–{len(classes)}")
        for number, (name, variants) in enumerate(classes.items(), 1):
            if args.class_id is not None and args.class_id != number:
                continue
            print(f"\n{'=' * 72}\n{title}  |  {number:02d}  |  {name}")
            for strategy, sentences in variants.items():
                print(f"\n{strategy}")
                for index, text in enumerate(sentences, 1):
                    print(f"  {index}. {text}")
        if args.dataset:
            return
    if args.dataset:
        parser.error("请选择 Houston2013、MUUFL 或 Trento")


if __name__ == "__main__":
    main()
