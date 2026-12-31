// Lambda function-URL entry: adapts the event to relay/core.ts, stores rooms in
// DynamoDB (items expire via TTL on `expires`).
import { DynamoDBClient } from '@aws-sdk/client-dynamodb';
import { DynamoDBDocumentClient, GetCommand, PutCommand } from '@aws-sdk/lib-dynamodb';
import type { APIGatewayProxyEventV2, APIGatewayProxyStructuredResultV2 } from 'aws-lambda';

import { handle, MAX_BODY, type Store } from './core';

const TABLE = process.env.TABLE ?? '';
const db = DynamoDBDocumentClient.from(new DynamoDBClient({}));

const store: Store = {
  async get(room, key) {
    const r = await db.send(new GetCommand({ TableName: TABLE, Key: { pk: room, sk: key } }));
    const item = r.Item;
    if (!item || (typeof item.expires === 'number' && item.expires * 1000 < Date.now())) return null; // TTL deletion lags
    return item.v as Record<string, unknown>;
  },
  async put(room, key, value, expiresAt) {
    await db.send(new PutCommand({ TableName: TABLE, Item: { pk: room, sk: key, v: value, expires: expiresAt } }));
  },
};

// CORS (only ORIGIN) is set on the function URL itself in sst.config.ts;
// adding the headers here too would duplicate them.
const HEADERS = { 'content-type': 'application/json', 'cache-control': 'no-store' };

export async function handler(event: APIGatewayProxyEventV2): Promise<APIGatewayProxyStructuredResultV2> {
  const method = event.requestContext.http.method;
  if (method === 'OPTIONS') return { statusCode: 204, headers: HEADERS, body: '' };
  let body = event.body ?? null;
  if (body && event.isBase64Encoded) body = Buffer.from(body, 'base64').toString('utf8');
  if (body && body.length > MAX_BODY) return { statusCode: 413, headers: HEADERS, body: '{"error":"body too large"}' };
  try {
    const r = await handle({ method, path: event.rawPath, query: event.queryStringParameters ?? {}, body }, store);
    return { statusCode: r.status, headers: HEADERS, body: JSON.stringify(r.body) };
  } catch (e) {
    console.error('relay error', e);
    return { statusCode: 500, headers: HEADERS, body: '{"error":"relay error"}' };
  }
}
