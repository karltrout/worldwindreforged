/*
 * WorldWind Reforged. Licensed under the Apache License, Version 2.0.
 */
package gov.nasa.worldwind.retrieve;

import com.sun.net.httpserver.HttpServer;
import gov.nasa.worldwind.util.WWIO;
import gov.nasa.worldwind.util.WWXML;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import javax.xml.stream.XMLEventReader;
import java.io.File;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.*;

public class RequestHeadersTest
{
    private static final byte[] BODY = "<?xml version=\"1.0\"?><doc/>".getBytes(StandardCharsets.UTF_8);

    private HttpServer server;
    private final AtomicReference<String> lastAuthorization = new AtomicReference<>();

    @Before
    public void startServer() throws Exception
    {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            lastAuthorization.set(exchange.getRequestHeaders().getFirst("Authorization"));
            exchange.getResponseHeaders().add("Content-Type", "text/xml");
            exchange.sendResponseHeaders(200, BODY.length);
            exchange.getResponseBody().write(BODY);
            exchange.close();
        });
        server.start();
    }

    @After
    public void stopServer()
    {
        RequestHeaders.setProvider(null);
        server.stop(0);
    }

    private URL url(String path) throws Exception
    {
        return new URL("http://127.0.0.1:" + server.getAddress().getPort() + path);
    }

    @Test
    public void retrieverSendsHeadersFromTheProvider() throws Exception
    {
        RequestHeaders.setProvider(u -> Map.of("Authorization", "Bearer one"));

        HTTPRetriever retriever = new HTTPRetriever(url("/tile.png"), r -> null);
        retriever.call();

        assertEquals(Retriever.RETRIEVER_STATE_SUCCESSFUL, retriever.getState());
        assertEquals("Bearer one", lastAuthorization.get());
    }

    @Test
    public void providerIsAskedOnEveryRequest() throws Exception
    {
        AtomicInteger calls = new AtomicInteger();
        RequestHeaders.setProvider(u -> Map.of("Authorization", "Bearer " + calls.incrementAndGet()));

        WWIO.readURLContentToBuffer(url("/a"), false);
        assertEquals("Bearer 1", lastAuthorization.get());
        WWIO.readURLContentToBuffer(url("/b"), false);
        assertEquals("Bearer 2", lastAuthorization.get());
    }

    @Test
    public void capabilitiesAndStreamsSendHeaders() throws Exception
    {
        RequestHeaders.setProvider(u -> Map.of("Authorization", "Bearer caps"));

        XMLEventReader reader = WWXML.openEventReaderURL(url("/wms?request=GetCapabilities"), true);
        reader.close();
        assertEquals("Bearer caps", lastAuthorization.get());

        lastAuthorization.set(null);
        try (InputStream in = WWIO.openStream(url("/x").toString()))
        {
            assertArrayEquals(BODY, in.readAllBytes());
        }
        assertEquals("Bearer caps", lastAuthorization.get());

        lastAuthorization.set(null);
        assertNotNull(WWXML.openDocumentURL(url("/doc.xml")));
        assertEquals("Bearer caps", lastAuthorization.get());
    }

    @Test
    public void noProviderMeansNoHeader() throws Exception
    {
        ByteBuffer buffer = WWIO.readURLContentToBuffer(url("/plain"), false);
        assertEquals(BODY.length, buffer.remaining());
        assertNull(lastAuthorization.get());
    }

    @Test
    public void providerCanSkipHostsAndFailuresDoNotBreakRequests() throws Exception
    {
        RequestHeaders.setProvider(u -> "other.example".equals(u.getHost()) ? Map.of("Authorization", "x") : null);
        WWIO.readURLContentToBuffer(url("/skip"), false);
        assertNull(lastAuthorization.get());

        RequestHeaders.setProvider(u -> {
            throw new IllegalStateException("token store unavailable");
        });
        ByteBuffer buffer = WWIO.readURLContentToBuffer(url("/fails"), false);
        assertEquals(BODY.length, buffer.remaining());
        assertNull(lastAuthorization.get());
    }

    @Test
    public void nonHttpUrlsDoNotConsultTheProvider() throws Exception
    {
        File file = File.createTempFile("request-headers", ".xml");
        file.deleteOnExit();
        Files.write(file.toPath(), BODY);

        AtomicInteger calls = new AtomicInteger();
        RequestHeaders.setProvider(u -> {
            calls.incrementAndGet();
            return Map.of("Authorization", "x");
        });

        try (InputStream in = WWIO.openURLStream(file.toURI().toURL()))
        {
            assertArrayEquals(BODY, in.readAllBytes());
        }
        assertEquals(0, calls.get());
    }
}
