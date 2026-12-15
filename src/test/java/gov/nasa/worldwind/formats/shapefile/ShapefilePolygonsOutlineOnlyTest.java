package gov.nasa.worldwind.formats.shapefile;

import gov.nasa.worldwind.render.BasicShapeAttributes;
import gov.nasa.worldwind.render.ShapeAttributes;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

import static org.junit.Assert.*;

/**
 * A layer that draws only outlines (no record draws an interior) must not triangulate its polygons: for detailed
 * coastlines that took minutes on the CPU, on the rendering thread. Its outlines must still be built.
 */
@RunWith(JUnit4.class)
public class ShapefilePolygonsOutlineOnlyTest
{
    private static final String FILE = "testData/shapefiles/florida_coast_test.shp";

    private static ShapefilePolygons polygons(boolean interior)
    {
        ShapeAttributes attrs = new BasicShapeAttributes();
        attrs.setDrawInterior(interior);
        attrs.setDrawOutline(true);
        return new ShapefilePolygons(new Shapefile(FILE), attrs, null, null);
    }

    private static ShapefilePolygons.ShapefileGeometry tessellate(ShapefilePolygons p)
    {
        p.updateInteriorNeeded();
        ShapefilePolygons.ShapefileGeometry geom = new ShapefilePolygons.ShapefileGeometry(p, p.getSector(), 1e-6);
        p.tessellate(geom);
        return geom;
    }

    @Test
    public void outlineOnlyLayerSkipsTriangulation()
    {
        ShapefilePolygons p = polygons(false);
        p.updateInteriorNeeded();
        assertFalse(p.interiorNeeded);
        ShapefilePolygons.ShapefileGeometry geom = tessellate(p);
        assertTrue(geom.outlineOnly);
        assertNull("nothing left for the render thread to triangulate", geom.gpuPendingData);
        assertFalse(geom.recordIndices.isEmpty());
        int outline = 0;
        for (ShapefilePolygons.RecordIndices ri : geom.recordIndices)
        {
            assertEquals(0, ri.interiorIndices.remaining());
            outline += ri.outlineIndices.remaining();
        }
        assertTrue("outlines are kept", outline > 0);
    }

    @Test
    public void filledLayerStillTriangulates()
    {
        ShapefilePolygons p = polygons(true);
        p.updateInteriorNeeded();
        assertTrue(p.interiorNeeded);
        ShapefilePolygons.ShapefileGeometry geom = tessellate(p);
        assertFalse(geom.outlineOnly);
        // Either triangulated at once (CPU path) or prepared for the GPU on the render thread.
        boolean triangles = false;
        for (ShapefilePolygons.RecordIndices ri : geom.recordIndices)
        {
            triangles |= ri.interiorIndices != null && ri.interiorIndices.remaining() > 0;
        }
        assertTrue(triangles || geom.gpuPendingData != null);
    }

    @Test
    public void turningInteriorsOnIsNoticed()
    {
        ShapefilePolygons p = polygons(false);
        p.updateInteriorNeeded();
        assertFalse(p.interiorNeeded);
        ShapeAttributes filled = new BasicShapeAttributes();
        filled.setDrawInterior(true);
        p.getRecord(0).setAttributes(filled);
        p.updateInteriorNeeded();
        assertTrue(p.interiorNeeded);
    }
}
