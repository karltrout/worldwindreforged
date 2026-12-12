/*
 * WorldWind Reforged. Licensed under the Apache License, Version 2.0.
 */
package gov.nasa.worldwind.retrieve;

import gov.nasa.worldwind.util.Logging;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.net.URL;
import java.net.URLConnection;
import java.util.Map;
import java.util.logging.Level;

/**
 * A process-wide hook that adds request headers, such as {@code Authorization}, to WorldWind's own HTTP requests:
 * tile and elevation retrieval ({@link URLRetriever}), capabilities documents ({@link
 * gov.nasa.worldwind.util.WWXML#openEventReaderURL}) and the URL streams opened by {@link
 * gov.nasa.worldwind.util.WWIO}.
 * <p>
 * The provider is asked for headers on <em>every</em> request, so a token refreshed during a session is picked up by
 * the next request without rebuilding layers. It is only consulted for HTTP and HTTPS connections; it should return
 * headers only for the hosts that need them, so credentials are never sent to third-party servers. Note that
 * {@link HttpURLConnection} keeps these headers when it follows a same-protocol redirect, so a server given a token
 * should not redirect to hosts that must not see it.
 * <p>
 * Example:
 * <pre>
 * RequestHeaders.setProvider(url -&gt; "gd.example.org".equals(url.getHost())
 *     ? Map.of("Authorization", "Bearer " + tokens.accessToken())
 *     : Map.of());
 * </pre>
 */
public final class RequestHeaders
{
    /** Supplies the extra headers for one request. */
    @FunctionalInterface
    public interface Provider
    {
        /**
         * Returns the headers to add to a request for {@code url}.
         *
         * @param url the URL being requested.
         *
         * @return header names and values; empty or {@code null} for none.
         */
        Map<String, String> headersFor(URL url);
    }

    private static volatile Provider provider;

    private RequestHeaders()
    {
    }

    /**
     * Sets the process-wide header provider.
     *
     * @param newProvider the provider, or {@code null} to add no headers.
     */
    public static void setProvider(Provider newProvider)
    {
        provider = newProvider;
    }

    /** @return the current provider, or {@code null} if none is set. */
    public static Provider getProvider()
    {
        return provider;
    }

    /**
     * Adds the provider's headers to an HTTP or HTTPS connection that has not been connected yet. Other connection
     * types (file, jar) are left alone. A provider that throws is logged and the request goes ahead without the extra
     * headers.
     *
     * @param connection the unconnected connection.
     */
    public static void apply(URLConnection connection)
    {
        Provider p = provider;
        if (p == null || !(connection instanceof HttpURLConnection))
        {
            return;
        }

        Map<String, String> headers;
        try
        {
            headers = p.headersFor(connection.getURL());
        }
        catch (RuntimeException e)
        {
            Logging.logger().log(Level.WARNING, "Request header provider failed for " + connection.getURL(), e);
            return;
        }

        if (headers != null)
        {
            headers.forEach((name, value) -> {
                if (name != null && value != null)
                {
                    connection.setRequestProperty(name, value);
                }
            });
        }
    }

    /**
     * Opens a connection to {@code url}, through {@code proxy} if one is given, and applies the provider's headers.
     *
     * @param url   the URL to open.
     * @param proxy the proxy, or {@code null} for a direct connection.
     *
     * @return the unconnected connection.
     *
     * @throws IOException if the connection cannot be opened.
     */
    public static URLConnection openConnection(URL url, Proxy proxy) throws IOException
    {
        URLConnection connection = proxy != null ? url.openConnection(proxy) : url.openConnection();
        apply(connection);
        return connection;
    }
}
